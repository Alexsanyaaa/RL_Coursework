"""Daily panel of the 31 stocks + LQDT for the forward run: frozen research snapshot (to 2026-10-20) + new sessions.

Runs on the server next to /opt/vkr-sandbox (uses its live.api / live.feed helpers, unchanged).
Conventions follow research.production_expansion.data:
- calendar: IMOEX sessions (MOEX ISS); market features from IMOEX close and the CBR key rate of the previous day;
- prices: complete T-Invest DAY candles with volume > 0 (eligible = such a candle exists); LQDT from MOEX ISS; marks forward-filled;
- dividends: T-Invest calendar, entitlement after lastBuyDate (ex = next session), dividendNet, paymentDate;
- GEMC stays quarantined (never eligible), as in training.
The snapshot prefix is never changed: recomputed market features and the 2026-10-20 closes must match it.
"""
from datetime import datetime,timedelta
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from .snapshot import load as load_snapshot

FUND='LQDT';QUARANTINE={'GEMC'}
SETTLE_HOUR=7  # broker DAY candles of session D become complete during the night; D is stored only from 07:00 MSK of D+1


def cutoff(now):
    """Last calendar day whose session may be stored (sessions are final from SETTLE_HOUR MSK of the next day)."""
    from live import feed
    return ((now.astimezone(feed.MSK)-timedelta(hours=SETTLE_HOUR)).date()-timedelta(days=1)).isoformat()


def iss_client(feed):
    """MOEX ISS client with retries: the server reaches ISS through a proxy where single requests can drop."""
    from data_pipeline.moex_client import MoexClient
    client=MoexClient(timeout=20,retries=4,pause=1.)
    client.session=feed.verified_session()
    return client


def market_features(close,rate):
    r=np.log(close).diff()
    return np.nan_to_num(np.c_[r*10,r.rolling(5).sum()*5,r.rolling(20).sum()*3,r.rolling(60).sum()*2,r.rolling(20).std()*np.sqrt(252),
                               rate,rate.diff(20)*5,1-close/close.rolling(60,min_periods=1).max()],nan=0.,posinf=0.,neginf=0.)


def _money(obj):
    from live.api import value
    return float(value(obj or {}))


def candles(api,uid,first,last):
    raw=api.call('MarketDataService','GetCandles',{'instrumentId':uid,'from':first+'T00:00:00Z','to':last+'T23:59:59Z','interval':'CANDLE_INTERVAL_DAY'})
    rows={};pending=[]
    for c in raw.get('candles',[]):
        day=c['time'][:10]
        if not c.get('isComplete'):pending.append(day);continue
        if int(c.get('volume',0))>0:
            if day in rows:raise RuntimeError('Duplicate candle '+uid+' '+day)
            rows[day]=(_money(c['open']),_money(c['close']))
    return rows,pending


def imoex_history(feed,last,cache=None,ApiError=RuntimeError):
    """IMOEX daily closes from 2013.  With a cache file only the last ~10 days are requested (the overlap must match);
    the full history (about 35 ISS pages, slow through the proxy) is downloaded once."""
    cache=Path(cache) if cache else None
    if cache and cache.exists():
        old=pd.read_csv(cache,parse_dates=['date'])
        start=str((old.date.max()-pd.Timedelta(days=10)).date())
        fresh=iss_client(feed).index_history('IMOEX',start,last);fresh['date']=pd.to_datetime(fresh.date)
        both=old.merge(fresh[['date','close']],on='date',suffixes=('','_new'))
        if len(both) and (np.abs(both.close-both.close_new)>1e-9).any():raise ApiError('Stored IMOEX closes changed')
        frame=pd.concat([old,fresh.loc[fresh.date>old.date.max(),['date','close']]],ignore_index=True)
    else:
        frame=iss_client(feed).index_history('IMOEX','2013-01-01',last);frame['date']=pd.to_datetime(frame.date)
        frame=frame[['date','close']]
    frame=frame.drop_duplicates('date').sort_values('date')
    if cache:
        tmp=cache.with_suffix('.pending');frame.to_csv(tmp,index=False);tmp.replace(cache)
    return frame


def build(api,instruments,snapshot,now,ApiError=RuntimeError,cache=None):
    """Return (panel, dividend calendars) using final sessions only (up to cutoff(now))."""
    from live import feed
    base=load_snapshot(snapshot);n=len(base.dates);cut=str(base.dates[-1]);last=cutoff(now)
    tickers=list(base.tickers[:31])+[FUND]
    index=imoex_history(feed,last,cache,ApiError)
    index=index.set_index('date').close.sort_index()
    if index.isna().any():raise ApiError('IMOEX with missing closes')
    old=pd.DatetimeIndex(base.dates)
    if not old.isin(index.index).all():raise ApiError('IMOEX calendar does not cover the snapshot')
    new=index.index[index.index>old[-1]];dates=old.append(new);asof=str(dates[-1].date())
    if (now.astimezone(feed.MSK).date()-dates[-1].date()).days>5:raise ApiError('Market data stale: '+asof)
    rates=feed.fetch_rates('2025-01-01',asof).set_index('date').key_rate.sort_index()/100
    rate=pd.Series(base.rate,index=old)
    # the panel uses the rate in force on the previous calendar day (a change is seen one session later)
    lagged=lambda idx:rates.reindex(idx-pd.Timedelta(days=1),method='ffill')
    check=lagged(old[old>='2025-06-01'])
    if np.abs(check.to_numpy()-rate[old>='2025-06-01'].to_numpy()).max()>1e-12:raise ApiError('Key-rate prefix differs from the snapshot')
    if len(new):
        add=lagged(new);add.index=new
        if add.isna().any():raise ApiError('No key rate for a new session')
        rate=pd.concat([rate,add])
    mf=market_features(index.reindex(dates),rate)
    if np.abs(mf[:n]-base.market_features).max()>1e-12:raise ApiError('Market-feature prefix differs from the snapshot')
    m=len(dates);k=len(tickers)
    opens=np.full((m,k),np.nan);closes=np.full((m,k),np.nan);observed=np.zeros((m,k),bool)
    opens[:n]=base.opens;closes[:n]=base.closes;observed[:n]=base.tradable;eligible=np.zeros((m,k),bool);eligible[:n]=base.eligible
    lots=np.ones((m,k));lots[:n]=base.daily_lots;pos={str(d.date()):i for i,d in enumerate(dates)}
    for j,t in enumerate(tickers):
        if t==FUND:  # the sandbox returns no fund candles; the research LQDT column is MOEX ISS (board TQBR)
            iss=iss_client(feed).daily_candles('LQDT',cut,asof,board='TQBR')
            rows={str(pd.Timestamp(d).date()):(float(o),float(c)) for d,o,c,v in zip(iss.date,iss.open,iss.close,iss.volume) if v>0}
        else:
            rows,pending=candles(api,instruments[t]['uid'],cut,asof)
            late=[d for d in pending if cut<d<=asof]
            # a stored session is never revised later, so an incomplete broker candle must not be forward-filled
            if late:raise ApiError('Broker candle not final yet: '+t+' '+late[0])
        if t not in QUARANTINE and base.eligible[n-1,j]:
            if cut not in rows:raise ApiError('No broker candle on the snapshot date for '+t)
            if abs(rows[cut][1]/base.closes[n-1,j]-1)>1e-4:raise ApiError('Unit or ticker mismatch against the snapshot: '+t)
        for day,(op,cl) in rows.items():
            i=pos.get(day)
            if i is None or i<n or min(op,cl)<=0:continue
            opens[i,j]=op;closes[i,j]=cl;observed[i,j]=True;eligible[i,j]=t not in QUARANTINE
        lots[n:,j]=int(instruments[t]['lot'])
    eligible[:,-1]=observed[:,-1]
    prev=pd.DataFrame(closes).ffill().to_numpy()
    jump=np.nanmax(np.abs(np.log(np.where(observed[n:],closes[n:],np.nan)/prev[n-1:-1])),initial=0.) if len(new) else 0.
    if jump>np.log(2.5):raise ApiError('Price jump > 2.5x after the snapshot; check for a split before trading')
    marks=pd.DataFrame(closes).ffill().fillna(1.).to_numpy();opens=np.where(observed,opens,marks)
    tradable=observed.copy()
    for t in QUARANTINE:tradable[:,tickers.index(t)]=False
    dividends={i:list(r) for i,r in base.dividends.items()};calendars={}
    today=now.astimezone(feed.MSK).date()
    for j,t in enumerate(tickers[:-1]):
        events=api.call('InstrumentsService','GetDividends',{'instrumentId':instruments[t]['uid'],'from':'2026-09-01T00:00:00Z',
                                                            'to':(today+timedelta(days=365)).isoformat()+'T23:59:59Z'}).get('dividends',[])
        calendars[t]=[e for e in events if e.get('lastBuyDate','')[:10]>=cut]
        for e in calendars[t]:
            buy=e.get('lastBuyDate','')[:10];pay=e.get('paymentDate','')[:10];amount=_money(e.get('dividendNet'))
            if not buy or amount<=0:continue
            ex=int(np.searchsorted(dates.values.astype('datetime64[D]'),np.datetime64(buy),side='right'))
            if ex<n or ex>=m:continue  # snapshot events are frozen; future entitlements are not known yet
            due=np.datetime64(pay or str((pd.Timestamp(e.get('recordDate','')[:10] or buy)+pd.Timedelta(days=30)).date()),'D')
            row=(j,amount,due)
            if row not in dividends.setdefault(ex,[]):dividends[ex].append(row)
    p=SimpleNamespace(dates=dates.values.astype('datetime64[D]'),tickers=tuple(tickers),opens=opens,closes=marks,tradable=tradable,eligible=eligible,
                      daily_lots=lots,lots=lots[-1].copy(),rate=rate.to_numpy(),market_features=mf,dividends=dividends,split_events=list(base.split_events),
                      fx_raw=np.zeros((m,2)),calendar_features=np.zeros((m,2)))
    return p,calendars


def save(folder,p,calendars,now):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    tmp=folder/'panel.pending.npz'
    np.savez_compressed(tmp,dates=p.dates.astype(str),tickers=np.asarray(p.tickers),opens=p.opens,closes=p.closes,tradable=p.tradable,eligible=p.eligible,
                        daily_lots=p.daily_lots,rate=p.rate,market_features=p.market_features)
    prior=folder/'panel.npz'
    if prior.exists():
        with np.load(prior,allow_pickle=False) as z:
            n=len(z['dates'])
            if list(z['dates'])!=list(p.dates.astype(str)[:n]) or not np.array_equal(z['closes'],p.closes[:n]) or not np.array_equal(z['eligible'],p.eligible[:n]):
                tmp.unlink();raise RuntimeError('Previously stored forward sessions changed')
    tmp.replace(prior)
    (folder/'dividends.json').write_text(json.dumps(dict(panel={str(i):[[int(j),float(a),str(d)] for j,a,d in r] for i,r in p.dividends.items()},calendars=calendars),ensure_ascii=False),encoding='utf8')
    (folder/'manifest.json').write_text(json.dumps(dict(asof=str(p.dates[-1]),fetched_at=now.isoformat(),cutoff=cutoff(now)),ensure_ascii=False),encoding='utf8')


def cached(folder,snapshot):
    folder=Path(folder);base=load_snapshot(snapshot)
    with np.load(folder/'panel.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
    d=json.loads((folder/'dividends.json').read_text(encoding='utf8'))
    p=SimpleNamespace(dates=a['dates'].astype('datetime64[D]'),tickers=tuple(a['tickers'].tolist()),opens=a['opens'],closes=a['closes'],tradable=a['tradable'],
                      eligible=a['eligible'],daily_lots=a['daily_lots'],lots=a['daily_lots'][-1].copy(),rate=a['rate'],market_features=a['market_features'],
                      dividends={int(i):[(j,x,np.datetime64(dd)) for j,x,dd in r] for i,r in d['panel'].items()},split_events=list(base.split_events),
                      fx_raw=np.zeros((len(a['dates']),2)),calendar_features=np.zeros((len(a['dates']),2)))
    return p,d['calendars']
