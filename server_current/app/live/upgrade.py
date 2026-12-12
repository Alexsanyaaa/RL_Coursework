"""Explicit six-agent sandbox release. Original stock schedule is preserved.

The legacy raw MOEX/LQDT feed remains immutable. Only the runtime fund column is
overlaid from actual TGLD candles; no gold prices are invented before inception.
"""
from copy import copy
from datetime import datetime,timezone,timedelta
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from common.artifacts import atomic_json
from live import feed
from live.api import ApiError,value
from live.policies import bundle_path
from train.freeze import sha256

FUND='TGLD@'
FUND_UID='de82be66-3b9b-4612-9572-61e3c6039013'
PERIODIC=('sac_primary','ppo_reference','td3_reference')
DAILY=('ppo_daily','sac_daily','td3_daily')


def resolve_fund(api):
    obj=api.call('InstrumentsService','GetInstrumentBy',{'idType':'INSTRUMENT_ID_TYPE_UID','id':FUND_UID})['instrument']
    if (obj.get('uid')!=FUND_UID or obj.get('ticker')!=FUND or obj.get('isin')!='RU000A101X50'
        or obj.get('currency','').lower()!='rub' or int(obj.get('lot',0))!=1):
        raise ApiError('TGLD identity mismatch')
    return obj


def fund_history(folder,api,asof):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    frozen=bundle_path()/'TGLD.csv';record=json.loads((bundle_path()/'manifest.json').read_text(encoding='utf8'))
    if sha256(frozen)!=record['files']['TGLD.csv']:raise ApiError('Frozen TGLD history changed')
    path=folder/'TGLD.csv';metadata=folder/'manifest.json'
    if path.exists():
        if not metadata.exists() or sha256(path)!=json.loads(metadata.read_text())['sha256']:raise ApiError('Runtime TGLD history changed')
        frame=pd.read_csv(path)
    else:frame=pd.read_csv(frozen)
    if frame.date.duplicated().any() or not frame.is_complete.all():raise ApiError('Invalid TGLD candles')
    if frame.date.max()<asof:
        first=str((pd.Timestamp(frame.date.max())+pd.Timedelta(days=1)).date())
        # DAY requests require more than one day. Include the previous known
        # candle in the query, then discard it without overwriting the prefix.
        query_first=str(frame.date.max())
        raw=api.call('MarketDataService','GetCandles',{'instrumentId':FUND_UID,'from':query_first+'T00:00:00Z',
            'to':asof+'T23:59:59Z','interval':'CANDLE_INTERVAL_DAY'})
        rows=[]
        for c in raw.get('candles',[]):
            date=c['time'][:10]
            if c.get('isComplete') and first<=date<=asof:
                rows.append(dict(date=date,time=c['time'],open=float(value(c['open'])),high=float(value(c['high'])),
                    low=float(value(c['low'])),close=float(value(c['close'])),volume=int(c['volume']),is_complete=True))
        atomic_json(folder/(first+'_'+asof+'_response.json'),raw)
        if rows:frame=pd.concat([frame,pd.DataFrame(rows)],ignore_index=True).sort_values('date')
        if frame.date.duplicated().any() or (frame[['open','close']]<=0).any().any():raise ApiError('Invalid TGLD extension')
        temporary=folder/'TGLD.pending';frame.to_csv(temporary,index=False);temporary.replace(path)
        atomic_json(metadata,dict(asof=asof,sha256=sha256(path),instrument_uid=FUND_UID,source='T-Invest complete DAY candles'))
    if (pd.Timestamp(asof)-pd.Timestamp(frame.date.max())).days>5:raise ApiError('Stale TGLD candles')
    return frame


def overlay_gold(base,raw):
    p=copy(base);index=pd.DatetimeIndex(p.dates);table=raw.copy();table['date']=pd.to_datetime(table.date);table=table.set_index('date')
    # Previous known close is for valuation only; missing candles are not tradable.
    close=table.close.reindex(index,method='ffill');exists=index.isin(table.index);known=close.notna().to_numpy()
    opening=table.open.reindex(index).fillna(close).fillna(1.)
    p.tickers=(*base.tickers[:-1],FUND);p.opens=base.opens.copy();p.closes=base.closes.copy()
    p.opens[:,-1]=opening.to_numpy();p.closes[:,-1]=close.fillna(1.).to_numpy()
    p.tradable=base.tradable.copy();p.tradable[:,-1]=exists&known
    p.eligible=base.eligible.copy();p.eligible[:,-1]=p.tradable[:,-1]
    p.features=base.features.copy();p.features[:,-1,:]=0.;p.features[:,-1,4]=p.eligible[:,-1]
    p.lots=base.lots.copy();p.lots[-1]=1
    p.daily_lots=base.daily_lots.copy();p.daily_lots[:,-1]=1
    return p


def data(engine,now,refresh=False):
    folder=engine.store.folder/'feed';meta=folder/'manifest.json';day=now.astimezone(feed.MSK).date().isoformat()
    from portfolio_lab.data import TICKERS
    if not engine.instruments or FUND not in engine.instruments or engine.store.get('instrument_day')!=day:
        engine.instruments={t:engine.api.instrument(t) for t in TICKERS};engine.instruments[FUND]=resolve_fund(engine.api)
        engine.store.set('instruments',engine.instruments);engine.store.set('instrument_day',day)
    legacy=engine.store.get('legacy_lqdt_instrument')
    if not legacy:
        legacy=engine.api.instrument('LQDT');engine.store.set('legacy_lqdt_instrument',legacy)
    inputs={t:engine.instruments[t] for t in TICKERS};inputs['LQDT']=legacy
    if refresh or not meta.exists() or json.loads(meta.read_text())['fetched_at'][:10]!=day:
        base,calendar=feed.synchronize(folder,engine.api,inputs,now)
    else:base,calendar=feed.cached(folder)
    raw=fund_history(engine.store.folder/'fund_feed',engine.api,str(base.dates[-1]))
    return overlay_gold(base,raw),calendar


def scheduled(role,asof,previous,elapsed,activation):
    if role in DAILY:
        return asof>=activation and (previous is None or previous['signal_date']<asof)
    return (previous is None or (previous['signal_date']<asof and previous['status'] in ('expired','partial'))
        or (role!='buy_hold' and elapsed>=21))


def sweep(engine,role,panel,prices,tag):
    if role=='buy_hold' or prices.get(FUND) is None or engine.store.get('halt:'+role,False):return
    anchor=engine.store.get('preserve_until_rebalance:'+role)
    if anchor:
        latest=engine.store.db.execute('SELECT signal_date FROM plans WHERE role=? ORDER BY signal_date DESC LIMIT 1',(role,)).fetchone()
        if not latest or latest['signal_date']<=anchor:return
    day=engine.clock().astimezone(feed.MSK).date().isoformat();marker='sweep_day:'+role
    if engine.store.get(marker)==day:return
    cash,_,_=engine.store.balance(role,panel.tickers)
    price=float(engine.limit_price(FUND,prices[FUND],'BUY'));lot=int(engine.instruments[FUND]['lot'])
    # Zero model brokerage on the fund; retain model slippage and actual sandbox fee coverage.
    buy=math.floor(max(0.,cash-1000)/(price*1.0005)/lot)*lot
    if buy*prices[FUND]>=500:engine.trade(role,FUND,buy,prices,tag)
    engine.store.set(marker,day)


def topup_quantities(cash,units,prices,limits,lots,reserve=100.):
    """Buy-only completion of the existing equal-stock control, in integer lots.

    Select the affordable next lot with the smallest incremental squared
    deviation from equal stock value. No prices or future returns are optimized.
    """
    units=np.asarray(units[:12],float).copy();prices=np.asarray(prices[:12],float)
    costs=np.asarray(limits[:12],float)*np.asarray(lots[:12],float)*1.001
    quantities=np.zeros(12);target=(cash+units@prices)/12;budget=max(0.,cash-reserve)
    for _ in range(10000):
        ids=np.flatnonzero(costs<=budget+1e-8)
        if not len(ids):break
        current=(units+quantities)*prices;delta=np.asarray(lots[:12])*prices
        score=((current+delta-target)**2-(current-target)**2)/costs
        j=min(ids,key=lambda k:(score[k],int(k)))
        quantities[j]+=lots[j];budget-=costs[j]
    else:raise ApiError('Buy-hold topup exceeded bounded lot count')
    if np.dot(quantities/np.asarray(lots[:12]),costs)>max(0.,cash-reserve)+1e-6:raise ApiError('Topup overspends cash')
    return quantities
