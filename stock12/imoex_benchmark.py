"""One fixed passive benchmark: official IMOEX price-index history, no funds or policy."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .checksum import sha256
from .metrics import _sharpe
from .panel import ROOT
DEFAULT_HISTORY=ROOT/'data/imoex_snapshot_20261026'


def load_history(folder=DEFAULT_HISTORY):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    if manifest['symbol']!='IMOEX' or sha256(folder/'IMOEX.csv')!=manifest['files']['IMOEX.csv']:
        raise ValueError('Changed or wrong benchmark history')
    return pd.read_csv(folder/'IMOEX.csv')


def year_result(panel,year,history,capital=100000.):
    start,end=panel.period(year)
    dates=pd.DatetimeIndex(pd.to_datetime(panel.dates[start:end+1])).as_unit('ns')
    observed=history[['TRADEDATE','CLOSE']].copy()
    observed['source_date']=pd.to_datetime(observed.TRADEDATE).astype('datetime64[ns]')
    observed=observed.sort_values('source_date')
    aligned=pd.merge_asof(pd.DataFrame({'date':dates}),observed[['source_date','CLOSE']],
                          left_on='date',right_on='source_date',direction='backward')
    if aligned.CLOSE.isna().any() or (aligned.source_date>aligned.date).any():
        raise ValueError('Index quote unavailable without reading the future')
    level=aligned.CLOSE.to_numpy(float)
    equity=capital*level/level[0]
    returns=np.diff(np.log(level))
    days=np.diff(dates.to_numpy())/np.timedelta64(1,'D')
    rf=np.log1p(panel.rate[start:end]*days/365)
    m=dict(total_return=float(equity[-1]/capital-1),excess_sharpe=_sharpe(returns-rf),
           max_drawdown=float((1-equity/np.maximum.accumulate(equity)).max()),
           year=year,first_source_date=str(aligned.source_date.iloc[0].date()),
           last_source_date=str(aligned.source_date.iloc[-1].date()),capital=capital,
           commission_rub=0.,slippage_rub=0.,funds_used=False,learning_used=False,
           zero_return_marks_on_closed_index_days=int((aligned.source_date.iloc[1:].to_numpy()==aligned.source_date.iloc[:-1].to_numpy()).sum()))
    log=pd.DataFrame(dict(date=dates.strftime('%Y-%m-%d'),index_source_date=aligned.source_date.dt.strftime('%Y-%m-%d'),
        index_close=level,equity=equity,log_return=np.r_[0.,returns],rf=np.r_[0.,rf],
        drawdown=1-equity/np.maximum.accumulate(equity)))
    return log,m
