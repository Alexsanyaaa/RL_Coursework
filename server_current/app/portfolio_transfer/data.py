"""Read the full existing history without changing the original experiment."""
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from common.dataset import DATA_DIR
from portfolio_lab.data import TICKERS,build_panel

DIVIDENDS=Path(__file__).with_name('dividends.json')


def load_panel():
    with sqlite3.connect((DATA_DIR/'moex.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as con:
        marks=','.join('?' for _ in TICKERS)
        candles=pd.read_sql_query(f'SELECT * FROM candles_daily WHERE ticker IN ({marks})',
                                 con,params=list(TICKERS),parse_dates=['date'])
        market=pd.read_sql_query("SELECT date,close FROM index_daily WHERE index_name='IMOEX'",con,parse_dates=['date'])
        macro=pd.read_sql_query('SELECT date,key_rate FROM macro_daily',con,parse_dates=['date'])
    if candles.duplicated(['ticker','date']).any() or (candles[['open','close']]<=0).any().any():
        raise ValueError('Invalid full-history prices')
    panel=build_panel(candles,market,macro,json.loads(DIVIDENDS.read_text(encoding='utf-8')))
    if not np.isfinite(panel.rate).all():
        raise ValueError('Missing historical risk-free rate')
    return panel
