"""Causal stock features and matured next-open labels; no ticker identities."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
LAGS=(1,5,21,63,126,252)


@dataclass
class Features:
    values: np.ndarray
    names: list
    eligible: np.ndarray


def events(panel):
    n=len(panel.dates);d=np.zeros((n,31));s=np.ones_like(d)
    for i,rows in panel.dividends.items():
        if i>=n:continue
        for j,amount,_ in rows:
            if j<31:d[i,j]+=amount
    for j,day,factor in panel.split_events:
        if j>=31:continue
        i=int(np.searchsorted(panel.dates,day))
        if i<n:s[i,j]*=factor
    return d,s


def ranks(values,eligible):
    """Ranks depend only on the contemporaneous, available cross section."""
    x=np.asarray(values,float);valid=np.asarray(eligible,bool)&np.isfinite(x)
    below=((x[:,None,:]<x[:,:,None])&valid[:,None,:]).sum(2)
    ties=((x[:,None,:]==x[:,:,None])&valid[:,None,:]).sum(2)
    count=valid.sum(1)[:,None]
    q=2*(below+.5*(ties-1))/np.maximum(count-1,1)-1
    return np.where(valid&(count>1),q,0.).astype(np.float32)


def build(panel):
    closes=panel.closes[:,:31];eligible=panel.eligible[:,:31].astype(bool)
    n=len(closes);div,split=events(panel)
    first=np.where(eligible.any(0),eligible.argmax(0),n)
    age=np.arange(n)[:,None]-first[None,:]
    daily=np.zeros_like(closes)
    daily[1:]=np.log((closes[1:]+div[1:])*split[1:]/closes[:-1])
    daily[age<=0]=0.
    total=np.cumsum(daily,axis=0)
    fields=[];names=[];returns={}
    def add(name,value):
        fields.append(np.asarray(value,dtype=np.float32));names.append(name)
    for lag in LAGS:
        value=np.zeros_like(closes)
        value[lag:]=total[lag:]-total[:-lag]
        known=eligible&(age>=lag)
        value=np.where(known,np.clip(value,-5,5),0.)
        returns[lag]=value
        add(f'tr{lag}',value);add(f'tr{lag}_known',known)
    for lag in (21,63):
        value=pd.DataFrame(daily).rolling(lag,min_periods=lag).std(ddof=1).to_numpy()*np.sqrt(252)
        known=eligible&(age>=lag)
        add(f'vol{lag}',np.where(known,np.clip(value,0,5),0.))
    for lag in (63,252):
        maximum=pd.DataFrame(total).rolling(lag,min_periods=1).max().to_numpy()
        add(f'drawdown{lag}',np.where(eligible,1-np.exp(total-maximum),0.))
    # Sum of yields as observed on past ex-dates, not a future dividend forecast.
    trailing=pd.DataFrame(div/closes).rolling(252,min_periods=1).sum().to_numpy()
    add('past_exdate_yield252',np.clip(trailing,0,2))
    for lag in (5,21,63,126):add(f'tr{lag}_rank',ranks(returns[lag],eligible&(age>=lag)))
    add('vol21_rank',ranks(fields[12],eligible&(age>=21)))
    add('past_exdate_yield252_rank',ranks(trailing,eligible))
    add('history_age252',np.clip(age/252,0,1))
    # Raw causal macro/FX/calendar: never use the production2022 normalizer here.
    for label,array in [('market',panel.market_features),('fx',panel.fx_raw),('calendar',panel.calendar_features)]:
        array=np.asarray(array)
        for k in range(array.shape[1]):add(f'{label}{k}',np.broadcast_to(array[:,k,None],(n,31)))
    x=np.stack(fields,axis=-1)
    if not np.isfinite(x).all():raise ValueError('Nonfinite forecast inputs')
    return Features(x,names,eligible)
