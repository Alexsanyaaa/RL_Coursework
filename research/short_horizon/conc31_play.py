"""Execution rules for the frozen 16k concentrated SAC ensemble (16 seeds x 2 checkpoints), chosen on validation.

Protocol: prompts/concentrated31_play16k_20261106.json
python -m research.short_horizon.conc31_play check            # baseline must reproduce results/top6_walkforward_annual.csv exactly
python -m research.short_horizon.conc31_play fold YEAR        # random search + one-at-a-time sweeps on Y-3..Y-1, then test Y
python -m research.short_horizon.conc31_play report
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from research.production_expansion.env import bounds
from . import server31 as s
from .continuous_allocator import statistics

s.TOPK=6;s.PREFIX='conc31';s.TAG='16k';s.SEEDS=tuple(range(16))
OUT=Path('runs/conc31_play16k_20261106')
SPACE=dict(n=list(range(1,21)),exact=[False,True],score_min=[None,-.5,0.,.25,.5],wmin=[0.,.03,.05,.10],
           weighting=['softmax','equal','rank'],temp=[1.,2.,3.,4.,5.,6.,8.],
           cap=[.10,.15,.20,.25,.33,.40,.50,.70,1.],interval=[1,2,3,5,10,15,21,42,63],filter=[0.,.10,.20,.30])
BASE=dict(n=6,m=1,score_min=None,wmin=0.,weighting='softmax',cap=.40,interval=21,filter=.20)  # + validated temp
N_RANDOM=500


def sample(rng):
    c={k:v[rng.integers(len(v))] for k,v in SPACE.items()}
    c['m']=c['n'] if c.pop('exact') else int(rng.integers(1,c['n']+1))
    return c


def _cap(groups_of,raw,cap):
    """Issuer groups first, then single stocks; cap never below equal split."""
    groups={}
    for n,g in enumerate(groups_of):groups.setdefault(g,[]).append(n)
    names=list(groups);gr=np.array([raw[groups[g]].sum() for g in names]);gcap=max(cap,1/len(names))
    assigned=np.zeros(len(names));free=np.ones(len(names),bool);rem=1.
    while free.any():
        prop=rem*gr[free]/gr[free].sum();ex=prop>gcap+1e-12
        if not ex.any():assigned[free]=prop;break
        idx=np.flatnonzero(free)[ex];assigned[idx]=gcap;free[idx]=False;rem-=gcap*len(idx)
    w=np.zeros(len(raw))
    for wt,g in zip(assigned,names):ks=groups[g];w[ks]=wt*raw[ks]/raw[ks].sum()
    if cap<.40:
        c=max(cap,1/len(w))
        for _ in range(100):
            over=w>c+1e-12
            if not over.any():break
            excess=(w[over]-c).sum();w[over]=c;free=w<c-1e-12
            if not free.any():break
            w[free]+=excess*w[free]/w[free].sum()
    return w


def decode(p,i,scores,c):
    sc=np.clip(np.asarray(scores,float),-1,1);out=np.zeros(len(p.tickers))
    order=sorted([j for j in range(s.N) if p.eligible[i,j]],key=lambda j:-sc[j])
    if not order:return out
    n=min(c['n'],len(order));m=min(c['m'],n);ids=order[:n]
    if c['score_min'] is not None:
        ids=order[:max(m,sum(sc[j]>c['score_min'] for j in ids))]
    def raw(ids):
        if c['weighting']=='equal':return np.ones(len(ids))
        if c['weighting']=='rank':return np.arange(len(ids),0,-1,dtype=float)
        z=c['temp']*sc[ids];return np.exp(z-z.max())
    if c['wmin']>0:
        r=raw(ids);r=r/r.sum();keep=max(m,int((r>=c['wmin']).sum()));ids=ids[:keep]  # raw is decreasing in rank
    w=_cap([s.ISSUER.get(p.tickers[j],p.tickers[j]) for j in ids],raw(ids),c['cap'])
    out[ids]=w;return out


class Env(s.Env31):
    def __init__(self,*a,cfg=None,**kw):super().__init__(*a,**kw);self.c=cfg

    def step(self,action):
        a=self.account;p=self.d.p;target=decode(p,a.i,action,self.c)
        change=float(np.abs(target[:s.N]-a.weights()[:s.N]).sum())
        wanted=target if change>=self.c['filter']-1e-12 or not a.units[:s.N].any() else None
        for k in range(self.c['interval']):
            a.advance(wanted if k==0 else None)
            if a.i>=a.end:break
        return self._obs(),0.,a.i>=a.end,False,{}


def play(data,pol,year,c,slip=.0005):
    st,en=bounds(data.p,f'{year}-01-01','2026-10-20' if year==2026 else f'{year}-12-31')
    env=Env(data,st,en,slip,temp=c['temp'],reward=False,cfg=c);obs,_=env.reset()
    while env.account.i<en:obs,*_=env.step(pol.predict(obs)[0])
    f=env.account.frame();r=statistics(f)
    r['positions']=float(f.stock_positions.iloc[1:].mean()) if 'stock_positions' in f else np.nan
    r['stock']=float(f.stock_opening_exposure.iloc[1:].mean());r['commission']=float(f.commission.sum()) if 'commission' in f else np.nan
    return r


def configs(temp0):
    rng=np.random.default_rng(20261106);rows=[('base',dict(BASE,temp=temp0))]
    rows+=[(f'random{q}',sample(rng)) for q in range(N_RANDOM)]
    sweeps=dict(exact_k=[dict(n=k,m=k) for k in range(1,21)],max_n=[dict(n=k) for k in range(1,21)],
                min_m=[dict(n=20,m=k,wmin=.05) for k in range(1,21)],interval=[dict(interval=v) for v in SPACE['interval']],
                cap=[dict(cap=v) for v in SPACE['cap']],filter=[dict(filter=v) for v in SPACE['filter']],
                weighting=[dict(weighting=v) for v in SPACE['weighting']],score_min=[dict(score_min=v) for v in SPACE['score_min']])
    for name,vs in sweeps.items():
        for v in vs:rows.append((f'sweep_{name}_'+'_'.join(f'{k}{x}' for k,x in v.items()),dict(BASE,temp=temp0,**v)))
    return rows


def fold(year):
    OUT.mkdir(parents=True,exist_ok=True);data,pol,temp0,_,_=s.ensemble('sac',year);val=(year-3,year-2,year-1);rows=[]
    done=OUT/f'validation_{year}.csv'
    for name,c in configs(temp0):
        st=[play(data,pol,y,c) for y in val]
        rows.append(dict(fold=year,name=name,cfg=json.dumps(c),valid_sharpe=float(np.mean([x['excess_sharpe'] for x in st])),
                         valid_return=float(np.mean([x['total_return'] for x in st])),valid_positions=float(np.mean([x['positions'] for x in st]))))
        if len(rows)%25==0:pd.DataFrame(rows).to_csv(done,index=False);print(year,len(rows),flush=True)
    v=pd.DataFrame(rows);v.to_csv(done,index=False)
    pick=v[~v.name.str.startswith('sweep')].sort_values(['valid_sharpe','valid_return'],ascending=False).iloc[0]
    tests=[('selected',json.loads(pick.cfg)),('baseline',dict(BASE,temp=temp0))]
    tests+=[(n,json.loads(c)) for n,c in zip(v.name,v.cfg) if n.startswith('sweep')]  # diagnostics only, never used to choose
    res=[]
    for name,c in tests:
        for slip in ((.0005,.001) if name in ('selected','baseline') else (.0005,)):
            res.append(dict(fold=year,name=name,slippage=slip,cfg=json.dumps(c),**play(data,pol,year,c,slip)))
    pd.DataFrame(res).to_csv(OUT/f'test_{year}.csv',index=False);print(year,'selected',pick['name'],pick.cfg,flush=True)


def check():
    data,pol,temp0,_,_=s.ensemble('sac',2024);r=play(data,pol,2024,dict(BASE,temp=temp0))
    ref=pd.read_csv('results/top6_walkforward_annual.csv').query("policy=='sac' and year==2024 and slippage==.0005").iloc[0]
    print('temp',temp0,'return',r['total_return'],'reference',ref.total_return,'diff',r['total_return']-ref.total_return)


def report():
    t=pd.concat(pd.read_csv(f) for f in sorted(OUT.glob('test_*.csv')));pd.set_option('display.width',250);pd.set_option('display.max_colwidth',200)
    main=t[t.name.isin(['selected','baseline'])]
    print(main[['fold','name','slippage','total_return','excess_sharpe','max_drawdown','positions','cfg']].round(3).to_string(index=False))
    print(main.groupby(['name','slippage'])[['total_return','excess_sharpe','max_drawdown','positions']].mean().round(4))
    v=pd.concat(pd.read_csv(f) for f in sorted(OUT.glob('validation_*.csv')))
    sw=t[t.name.str.startswith('sweep')].groupby('name')[['total_return','excess_sharpe','positions']].mean()
    sw['valid_sharpe']=v[v.name.str.startswith('sweep')].groupby('name').valid_sharpe.mean()
    print(sw.round(3).to_string())


if __name__=='__main__':
    {'check':check,'report':report}.get(sys.argv[1],lambda:fold(int(sys.argv[2])))()
