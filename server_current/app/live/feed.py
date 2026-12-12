"""Separate causal forward dataset. Frozen research data are opened read-only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from io import StringIO
import json
from pathlib import Path
import pickle
import re
import sqlite3
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common.dataset import DATA_DIR
from data_pipeline.moex_client import MoexClient
from data_pipeline.cbr_client import usd_rub_history
from live.snapshots import history_frame, rates_frame, dividend_extension, frozen_panel, FX
from learning_trade.data import ROOT, DATA, normalize_fund
from learning_trade.io import atomic_csv, atomic_json, replace_retry
from portfolio_lab.data import TICKERS, LOTS, build_panel
from live.api import verified_session, value, ApiError
from train.freeze import sha256

MSK = ZoneInfo('Europe/Moscow')
FROZEN = ROOT/'results_fresh_window_20261020'
DERIVED={'features','total_index','market_features','fx_raw','calendar_features'}


def preserve_prefix(reference,panel,names):
    """Permit only platform arithmetic noise, then retain archived bytes exactly."""
    n=len(reference.dates)
    for name in names:
        expected=getattr(reference,name);actual=getattr(panel,name)[:n]
        if name in DERIVED:
            np.testing.assert_allclose(actual,expected,rtol=0,atol=5e-12,equal_nan=False,
                                       err_msg='Historical derived values changed: '+name)
        else:
            np.testing.assert_array_equal(actual,expected,err_msg='Historical source data changed: '+name)
    for name in names:
        array=getattr(panel,name).copy();array[:n]=getattr(reference,name);setattr(panel,name,array)


def public_client():
    client = MoexClient(timeout=8, retries=1, pause=0)
    client.session = verified_session()
    return client


def fetch_rates(first, last):
    response = verified_session().get('https://www.cbr.ru/hd_base/KeyRate/', params={
        'UniDbQuery.Posted':'True','UniDbQuery.From':pd.Timestamp(first).strftime('%d.%m.%Y'),
        'UniDbQuery.To':pd.Timestamp(last).strftime('%d.%m.%Y')}, timeout=12)
    response.raise_for_status()
    pairs = re.findall(r'<td>\s*(\d{2}\.\d{2}\.\d{4})\s*</td>\s*<td>\s*(\d+,\d+)\s*</td>', response.text)
    frame = pd.DataFrame([(pd.to_datetime(d,format='%d.%m.%Y'),float(v.replace(',','.'))) for d,v in pairs],columns=['date','key_rate'])
    if frame.empty:
        raise ApiError('ЦБ не вернул подтверждённую ключевую ставку')
    return frame.sort_values('date')


def synchronize(folder, api, instruments, now=None):
    now = (now or datetime.now(MSK)).astimezone(MSK); last = (now.date()-timedelta(days=1)).isoformat()
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    old = frozen_panel(); cut = str(old.dates[-1]); first = str(np.datetime64(cut)+np.timedelta64(1,'D'))
    if last < cut:
        raise ApiError('Часы компьютера раньше замороженной истории')
    client = public_client()
    market_new = client.index_history('IMOEX', first, last)
    if not market_new.empty:
        market_new['date'] = pd.to_datetime(market_new.date)
        market_new = market_new[['date','close']]
    else:
        market_new = pd.DataFrame(columns=['date','close'])
    asof = market_new.date.max().date().isoformat() if not market_new.empty else cut
    if (now.date()-pd.Timestamp(asof).date()).days > 5:
        raise ApiError('Рыночные данные устарели: '+asof)
    new_parts = []
    def fetch(ticker):
        # MOEX ISS history uses TQBR for this research fund; broker identifier
        # independently resolves its TQTF class. Never substitute instrument UID.
        frame = public_client().daily_candles(ticker, first, asof,board='TQBR')
        if frame.empty and not market_new.empty:
            raise ApiError('Нет новых свечей '+ticker)
        if not frame.empty:
            frame['date'] = pd.to_datetime(frame.date)
            # Retain the original index-defined main-session calendar.
            # Missing or duplicated required sessions still fail the check below.
            frame = frame.loc[frame.date.isin(market_new.date)].copy()
            if frame.date.tolist() != market_new.date.tolist():
                raise ApiError('Неполное покрытие торговых сессий '+ticker)
        return frame
    if not market_new.empty:
        with ThreadPoolExecutor(max_workers=4) as executor:
            new_parts = list(executor.map(fetch, old.tickers))
    events, evidence = dividend_extension(); calendars = {}
    for ticker in TICKERS:
        calendars[ticker] = api.call('InstrumentsService','GetDividends',{
            'instrumentId':instruments[ticker]['uid'],
            'from':cut+'T00:00:00Z','to':(now.date()+timedelta(days=365)).isoformat()+'T23:59:59Z'}).get('dividends',[])
        for event in calendars[ticker]:
            buy = event.get('lastBuyDate'); record = event.get('recordDate')
            if not buy or not record:
                continue
            buy = buy[:10]; record = record[:10]; amount = float(value(event.get('dividendNet',{})))
            # Future dividend calendar never enters current observations.
            if amount > 0 and buy >= cut and buy < asof:
                row = [buy,record,amount]
                if row not in events[ticker]:
                    events[ticker].append(row)
    with closing(sqlite3.connect((DATA_DIR/'moex.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as con:
        marks = ','.join('?' for _ in TICKERS)
        candles = pd.read_sql_query(f'SELECT * FROM candles_daily WHERE ticker IN ({marks})',con,params=list(TICKERS),parse_dates=['date'])
        market = pd.read_sql_query("SELECT date,close FROM index_daily WHERE index_name='IMOEX'",con,parse_dates=['date'])
        macro = pd.read_sql_query('SELECT date,key_rate FROM macro_daily',con,parse_dates=['date'])
    fund = normalize_fund(pd.read_csv(DATA/'liquidity_raw.csv')); fund['date']=pd.to_datetime(fund.date)
    parts = [candles,fund[['date','ticker','open','close','volume','value']]]
    for ticker in old.tickers:
        frame = history_frame(FROZEN/'raw'/f'{ticker}.json'); frame['ticker']=ticker
        parts.append(frame[['date','ticker','open','close','volume','value']])
    parts.extend(new_parts)
    candles = pd.concat(parts,ignore_index=True)
    market = pd.concat([market,history_frame(FROZEN/'raw/IMOEX.json')[['date','close']],market_new],ignore_index=True).sort_values('date')
    rates = rates_frame(FROZEN/'raw/key_rate.html')
    macro = pd.concat([macro,rates[rates.date > '2026-09-03']],ignore_index=True).sort_values('date')
    if asof > cut:
        rates = fetch_rates(cut, asof)
        if rates.date.max() < pd.Timestamp(asof):
            raise ApiError('Нет ключевой ставки на последнюю торговую дату')
        macro = pd.concat([macro,rates[rates.date > cut]],ignore_index=True).sort_values('date')
    if candles.duplicated(['date','ticker']).any() or market.date.duplicated().any() or macro.date.duplicated().any():
        raise ApiError('Повторяющиеся даты рыночных данных')
    panel = build_panel(candles,market,macro,events,old.tickers,old.lots)
    n = len(old.dates); extra = len(panel.dates)-n
    panel.daily_lots = np.r_[old.daily_lots,np.tile([int(instruments[t]['lot']) for t in old.tickers],(extra,1))]
    panel.short_allowed = np.zeros_like(panel.eligible); panel.short_allowed[:n]=old.short_allowed
    panel.shortable = old.shortable.copy()
    panel.eligible = panel.eligible.copy()
    panel.eligible[:,-1]=panel.tradable[:,-1]; panel.features[:,-1,4]=panel.eligible[:,-1]
    close = market.set_index('date').close.reindex(pd.DatetimeIndex(panel.dates)); r=np.log(close).diff()
    panel.market_features = np.nan_to_num(np.c_[r*10,r.rolling(5).sum()*5,r.rolling(20).sum()*3,
        r.rolling(60).sum()*2,r.rolling(20).std()*np.sqrt(252),panel.rate,
        pd.Series(panel.rate).diff(20)*5,1-close/close.rolling(60,min_periods=1).max()],nan=0.,posinf=0.,neginf=0.)
    fx = pd.read_csv(FX/'usd_rub.csv',parse_dates=['date'])
    if fx.date.max() < pd.Timestamp(asof):
        addition = usd_rub_history(str(fx.date.max().date()),asof); addition['date']=pd.to_datetime(addition.date)
        fx = pd.concat([fx,addition],ignore_index=True).drop_duplicates('date',keep='last').sort_values('date')
    rate = fx.set_index('date').usd_rub.reindex(pd.DatetimeIndex(panel.dates),method='ffill')
    if rate.isna().any() or (pd.Timestamp(asof)-fx.date.max()).days > 5:
        raise ApiError('Устарел или отсутствует курс ЦБ')
    log = np.log(rate); panel.fx_raw=np.nan_to_num(np.c_[log.diff(20),log.diff(60)],nan=0.)
    phase=2*np.pi*(pd.DatetimeIndex(panel.dates).dayofyear.to_numpy()-1)/365.25
    panel.calendar_features=np.c_[np.sin(phase),np.cos(phase)]
    preserve_prefix(old,panel,('dates','opens','closes','tradable','eligible','features','total_index','market_features','fx_raw','calendar_features','rate','daily_lots'))
    prior = folder/'panel.pkl'
    if prior.exists():
        with prior.open('rb') as stream: previous=pickle.load(stream)
        preserve_prefix(previous,panel,('dates','opens','closes','tradable','eligible','features','total_index','market_features','fx_raw','calendar_features','rate','daily_lots'))
    temporary=folder/'panel.pending'; temporary.write_bytes(pickle.dumps(panel,protocol=pickle.HIGHEST_PROTOCOL)); replace_retry(temporary,prior)
    atomic_json(folder/'dividends.json',calendars)
    atomic_json(folder/'manifest.json',dict(asof=asof,fetched_at=now.isoformat(),panel_sha256=sha256(prior),
        calendar_sha256=sha256(folder/'dividends.json'),
        frozen_panel_sha256=sha256(FROZEN/'panel.pkl'),past_prefix_exact=True,source='MOEX ISS/CBR/T-Invest dividend calendar'))
    atomic_csv(candles[candles.date > cut],folder/'new_candles.csv')
    return panel,calendars


def cached(folder):
    folder=Path(folder); manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if sha256(folder/'panel.pkl') != manifest['panel_sha256']:
        raise ApiError('Изменён forward-датасет')
    if sha256(folder/'dividends.json') != manifest.get('calendar_sha256'):
        raise ApiError('Изменён календарь дивидендов; обновите снимок данных')
    with (folder/'panel.pkl').open('rb') as stream:
        panel=pickle.load(stream)
    return panel,json.loads((folder/'dividends.json').read_text(encoding='utf-8'))
