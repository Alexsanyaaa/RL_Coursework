from contextlib import closing
import json
from pathlib import Path
import pickle
import sqlite3
import numpy as np
import pandas as pd
from common.dataset import DATA_DIR
from portfolio_lab.data import TICKERS,LOTS,build_panel
from portfolio_transfer.data import DIVIDENDS

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data_learning_trade'
FAMILIES=('defensive','universal')
SPLIT_DATE='2020-03-24'


def normalize_fund(raw):
    """Common post-split units; 1 old VTBM share equals 1000 common units."""
    raw=raw.sort_values('date').copy()
    if raw.date.duplicated().any():
        raise ValueError('Duplicate fund trading date')
    pre=raw.date<SPLIT_DATE
    for col in ('open','close'):
        raw.loc[pre,col]/=1000
    raw.loc[pre,'volume']*=1000
    raw['lot']=np.where(pre,1000,1)
    raw['ticker']='LQDT'
    finite=raw.close.dropna()
    if (finite<=0).any() or (finite.pct_change().abs()>.05).any():
        raise ValueError('Unexplained large money-fund price discontinuity')
    return raw


def make_panel(family):
    if family not in FAMILIES:
        raise ValueError(family)
    with closing(sqlite3.connect((DATA_DIR/'moex.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as con:
        marks=','.join('?' for _ in TICKERS)
        candles=pd.read_sql_query(f'SELECT * FROM candles_daily WHERE ticker IN ({marks})',con,params=list(TICKERS),parse_dates=['date'])
        market=pd.read_sql_query("SELECT date,close FROM index_daily WHERE index_name='IMOEX'",con,parse_dates=['date']).sort_values('date')
        macro=pd.read_sql_query('SELECT date,key_rate FROM macro_daily',con,parse_dates=['date']).sort_values('date')
    events=json.loads(DIVIDENDS.read_text(encoding='utf-8'))
    tickers=TICKERS; lots=LOTS.copy(); fund=None
    if family=='defensive':
        fund=normalize_fund(pd.read_csv(DATA/'liquidity_raw.csv'))
        fund['date']=pd.to_datetime(fund.date)
        candles=pd.concat([candles,fund[['date','ticker','open','close','volume','value']]],ignore_index=True)
        events['LQDT']=[];tickers=(*TICKERS,'LQDT');lots=np.r_[lots,1]
    panel=build_panel(candles,market,macro,events,tickers,lots)
    n=len(panel.dates)
    panel.daily_lots=np.tile(lots,(n,1))
    if fund is not None:
        panel.eligible=panel.eligible.copy()
        s=fund.set_index('date').lot.reindex(pd.DatetimeIndex(panel.dates)).ffill().fillna(1000)
        panel.daily_lots[:,-1]=s.to_numpy(float)
        # A money-market asset does not need an equity momentum/liquidity ranking.
        panel.eligible[:,-1]=panel.tradable[:,-1]
        panel.features[:,-1,4]=panel.eligible[:,-1]
    forbidden=set(json.loads((DATA_DIR/'short_forbidden.json').read_text(encoding='utf-8'))['forbidden'])
    panel.short_allowed=np.tile(np.array([t not in forbidden for t in tickers]),(n,1))
    ban=(panel.dates>=np.datetime64('2022-02-24'))&(panel.dates<=np.datetime64('2022-05-31'))
    panel.short_allowed[ban]=False
    if fund is not None:panel.short_allowed[:,-1]=False
    panel.shortable=np.ones(len(tickers),bool)  # Actual checks use date-dependent short_allowed.
    close=market.set_index('date').close.reindex(pd.DatetimeIndex(panel.dates))
    r=np.log(close).diff()
    m=np.c_[r*10,r.rolling(5).sum()*5,r.rolling(20).sum()*3,r.rolling(60).sum()*2,
            r.rolling(20).std()*np.sqrt(252),panel.rate,
            pd.Series(panel.rate).diff(20)*5,1-close/close.rolling(60,min_periods=1).max()]
    panel.market_features=np.nan_to_num(m,nan=0.,posinf=0.,neginf=0.)
    if not np.isfinite(panel.rate).all():raise ValueError('Missing historical key rate')
    return panel


def load_panel(family):
    with (DATA/f'{family}.pkl').open('rb') as f:
        return pickle.load(f)
