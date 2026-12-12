"""Causal panel for a small, explicitly fixed research universe; no val/test reads."""
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from common.dataset import DATA_DIR

TICKERS = ('GAZP','LKOH','MOEX','MTSS','RTKM','RTKMP','SBER','SBERP','SNGS','SNGSP','TATN','TATNP')
# Current MOEX TQBR lots as a fixed scenario, NOT a historical lot-size reconstruction.
LOTS = np.array([10,1,10,10,10,10,1,1,100,10,1,1], dtype=float)
LOT_SOURCE = 'https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities.json'
DIVIDENDS = Path(__file__).with_name('dividends.json')
YEARS = (2018,2019,2020)
PAIRS = (('SBER','SBERP'),('TATN','TATNP'),('SNGS','SNGSP'),('RTKM','RTKMP'))


@dataclass
class Panel:
    dates: np.ndarray
    tickers: tuple
    opens: np.ndarray
    closes: np.ndarray
    tradable: np.ndarray
    eligible: np.ndarray
    features: np.ndarray
    momentum: np.ndarray
    total_index: np.ndarray
    rate: np.ndarray
    market_ret: np.ndarray
    dividends: dict
    lots: np.ndarray
    shortable: np.ndarray | None = None

    def period(self, year):
        dates = pd.DatetimeIndex(self.dates)
        idx = np.flatnonzero(dates.year == year)
        if not len(idx) or idx[0] == 0:
            raise ValueError(f'No complete year {year}')
        # Previous close is initial decision; first fill is first open of the year.
        return int(idx[0]-1), int(idx[-1])


def build_panel(candles, market, macro, events, tickers=TICKERS, lots=LOTS):
    dates = pd.DatetimeIndex(market.date.sort_values().unique())
    def wide(col):
        return candles.pivot(index='date',columns='ticker',values=col).reindex(index=dates,columns=tickers)
    raw_close, raw_open = wide('close'), wide('open')
    tradable = raw_close.notna() & raw_open.notna() & (wide('volume') > 0)
    close = raw_close.ffill()
    opened = raw_open.fillna(close.shift(1))
    div = np.zeros(close.shape)
    by_day = {}
    for j, ticker in enumerate(tickers):
        if ticker not in events:
            raise ValueError(f'No explicit dividend coverage: {ticker}')
        for buy, record, amount in events[ticker]:
            candidates = np.flatnonzero((dates > pd.Timestamp(buy)) & tradable[ticker].to_numpy())
            if not len(candidates):
                continue
            i = int(candidates[0])
            if dates[i] > pd.Timestamp(record) + pd.Timedelta(days=7):
                raise ValueError(f'Cannot map dividend ex-date: {ticker} {record}')
            due = np.datetime64(pd.Timestamp(record) + pd.Timedelta(days=30), 'D')
            div[i,j] += amount
            by_day.setdefault(i, []).append((j,float(amount),due))
    total = np.log((close + div) / close.shift(1)).fillna(0).cumsum()
    # Observed dividend only: no calendar of future payments in model inputs.
    mom = total.shift(21) - total.shift(126)
    r = total.diff()
    ret20, ret60 = total.diff(20), total.diff(60)
    vol = r.rolling(20,min_periods=20).std()
    liq = wide('value').rolling(60,min_periods=40).median()
    eligible = (tradable.cumsum() >= 126) & (liq >= 10_000_000) & tradable & mom.notna()
    market = market.set_index('date').reindex(dates)
    market_ret = np.log(market.close).diff(20)
    macro = macro.set_index('date').sort_index()
    rate = macro.key_rate.reindex(dates,method='ffill') / 100
    feature_parts = [ret20*5,ret60*3,mom*3,vol*np.sqrt(252),eligible.astype(float)]
    features = np.stack([x.fillna(0).clip(-5,5).to_numpy(float) for x in feature_parts],axis=-1)
    # No backward fill: unavailable prelisting prices are inert, never tradable.
    return Panel(dates.to_numpy(dtype='datetime64[D]'),tuple(tickers),
                 opened.fillna(1).to_numpy(float), close.fillna(1).to_numpy(float),
                 tradable.to_numpy(bool), eligible.to_numpy(bool), features,
                 mom.fillna(-1e6).to_numpy(float), total.to_numpy(float),
                 rate.to_numpy(float), market_ret.fillna(0).to_numpy(float),by_day,np.asarray(lots,float))


def load_panel():
    with sqlite3.connect((DATA_DIR/'moex.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as con:
        marks = ','.join('?' for _ in TICKERS)
        candles = pd.read_sql_query(f'SELECT * FROM candles_daily WHERE ticker IN ({marks}) AND date <= ?',
                                    con,params=[*TICKERS,'2020-12-31'],parse_dates=['date'])
        market = pd.read_sql_query("SELECT date,close FROM index_daily WHERE index_name='IMOEX' AND date <= ?",
                                   con,params=['2020-12-31'],parse_dates=['date'])
        macro = pd.read_sql_query('SELECT date,key_rate FROM macro_daily WHERE date <= ?',
                                  con,params=['2020-12-31'],parse_dates=['date'])
    if candles.duplicated(['ticker','date']).any() or (candles[['open','close']] <= 0).any().any():
        raise ValueError('Invalid candle data')
    panel = build_panel(candles,market,macro,json.loads(DIVIDENDS.read_text(encoding='utf-8')))
    forbidden = set(json.loads((DATA_DIR/'short_forbidden.json').read_text(encoding='utf-8'))['forbidden'])
    panel.shortable = np.array([t not in forbidden for t in panel.tickers])
    if not np.isfinite(panel.rate).all():
        raise ValueError('Missing historical key rate')
    return panel
