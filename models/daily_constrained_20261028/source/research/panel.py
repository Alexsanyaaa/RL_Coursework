from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json
import numpy as np
import pandas as pd
from .checksum import sha256

ROOT=Path(__file__).resolve().parents[1]

class Panel(SimpleNamespace):
    def period(self,year):
        dates=pd.DatetimeIndex(self.dates);idx=np.flatnonzero(dates.year==year)
        if not len(idx) or idx[0]==0:raise ValueError(f'No complete year {year}')
        return int(idx[0]-1),int(idx[-1])

def load_panel():
    folder=ROOT/'data';manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name,digest in manifest['files'].items():
        if Path(name).name!=name or sha256(folder/name)!=digest:raise ValueError('Changed panel data')
    with np.load(folder/'panel.npz',allow_pickle=False) as src:
        p=Panel(**{k:src[k].copy() for k in src.files})
    p.tickers=tuple(p.tickers.tolist())
    p.dividends={int(k):[(int(j),float(amount),np.datetime64(due,'D')) for j,amount,due in values]
        for k,values in json.loads((folder/'dividends.json').read_text(encoding='utf8')).items()}
    folder=folder/'tmon';meta=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    if sha256(folder/'candles.csv')!=meta['sha256']:raise ValueError('Changed TMON history')
    return overlay(p,pd.read_csv(folder/'candles.csv'))

def overlay(panel,frame):
    p=deepcopy(panel);index=pd.DatetimeIndex(p.dates)
    raw=frame.copy();raw['date']=pd.to_datetime(raw.date);raw=raw.set_index('date').reindex(index)
    valid=raw.open.notna()&raw.close.notna()&(raw.volume.fillna(0)>0)
    close=raw.close.ffill().fillna(1.)
    p.tickers=(*p.tickers[:-1],'TMON@');p.opens[:,-1]=raw.open.fillna(close.shift(1)).fillna(1.).to_numpy()
    p.closes[:,-1]=close.to_numpy();p.tradable[:,-1]=valid.to_numpy();p.eligible[:,-1]=valid.to_numpy()
    p.lots[-1]=1
    if hasattr(p,'daily_lots'):p.daily_lots[:,-1]=1
    p.features[:,-1,:]=0.;p.features[:,-1,4]=valid.to_numpy();p.momentum[:,-1]=0.
    returns=np.log(close).diff().fillna(0.);first=np.flatnonzero(valid.to_numpy())
    if len(first):returns.iloc[first[0]]=0.
    p.total_index[:,-1]=returns.cumsum().to_numpy()
    if hasattr(p,'short_allowed'):p.short_allowed[:,-1]=False
    if p.shortable is not None:p.shortable[-1]=False
    return p
