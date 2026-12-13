"""The server 21-session recipe rebuilt on the verified 31-stock panel (no hand-picked 12).

Per test year Y (fold): TRAIN 2015..Y-4, VALIDATION annual restarts Y-3..Y-1, TEST Y.
Each stock has its own output (ticker identity kept, like the server 12-stock actors).
Per algorithm and fold: 4 seeds x 2000 decisions, checkpoints every 250; the two best
checkpoints of each seed by mean validation excess Sharpe form an 8-actor ensemble (mean of
scores); temperature chosen among (2, 3, 4, 5) on the same validation years.  Decision every
21 sessions, 20% change filter, 40% issuer cap, TraderAccount (0.05%, LQDT, lots, subscription).
Reward: 100 x (log return - equal-weight eligible 31 basket log return), as the server «Market».
Protocol: prompts/server31_recipe_20261105.json
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from research.panel import ROOT
from research.protected_expansion.run import write
from research.production_expansion.env import bounds
from research.trader_expansion.account import TraderAccount
from .continuous_allocator import statistics
from .pit_selector import Data,create,CLASSES,ISSUER

N=31;INTERVAL=21;TEMPS=(2.,3.,4.,5.);SEEDS=(0,1,2,3)
TOPK=None  # set to an int for the concentrated variant (prompts/concentrated31_20261105.json)
PREFIX='server31'
TAG='2k'


def decode(p,i,scores,temp):
    w=np.zeros(len(p.tickers));ids=[j for j in range(N) if p.eligible[i,j]]
    if not ids:return w
    if TOPK:
        sc=np.asarray(scores,float);ids=sorted(ids,key=lambda j:-sc[j])[:TOPK]
    s=temp*np.clip(np.asarray(scores,float)[ids],-1,1);raw=np.exp(s-s.max())
    groups={}
    for k,j in enumerate(ids):groups.setdefault(ISSUER.get(p.tickers[j],p.tickers[j]),[]).append(k)
    names=list(groups);gr=np.array([raw[groups[n]].sum() for n in names]);cap=max(.4,1/len(names))
    assigned=np.zeros(len(names));free=np.ones(len(names),bool);rem=1.
    while free.any():
        prop=rem*gr[free]/gr[free].sum();ex=prop>cap+1e-12
        if not ex.any():assigned[free]=prop;break
        idx=np.flatnonzero(free)[ex];assigned[idx]=cap;free[idx]=False;rem-=cap*len(idx)
    for wt,n in zip(assigned,names):
        ks=groups[n];w[[ids[k] for k in ks]]=wt*raw[ks]/raw[ks].sum()
    return w


class Env31(gym.Env):
    def __init__(self,data,start,end,slip=.0005,episode=None,temp=4.,reward=True):
        super().__init__();self.d=data;self.start=start;self.end=end;self.slip=slip;self.episode=episode;self.temp=temp;self.with_reward=reward
        self.observation_space=spaces.Box(-10,10,(N*7+8+3,),dtype=np.float32);self.action_space=spaces.Box(-1,1,(N,),dtype=np.float32)

    def _obs(self):
        a=self.account;p=self.d.p;i=a.i;w=a.weights();nav=max(a.equity(p.closes[i]),1.);x=np.zeros((N,7))
        el=p.eligible[i,:N].astype(bool);x[el,:6]=(self.d.stock[i,el]-self.d.mean)/self.d.std;x[:,6]=w[:N]
        m=(p.market_features[i]-self.d.mmean)/self.d.mstd
        return np.clip(np.r_[x.reshape(-1),m,[w[:N].sum(),w[-1],1-nav/a.peak]],-10,10).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);s,e=self.start,self.end
        if self.episode:s=int(self.np_random.integers(s,max(s,e-self.episode)+1));e=min(e,s+self.episode)
        self.account=TraderAccount(self.d.p,s,e,self.slip);return self._obs(),{}

    def step(self,action):
        a=self.account;p=self.d.p;signal=a.i;target=decode(p,signal,action,self.temp)
        change=float(np.abs(target[:N]-a.weights()[:N]).sum());wanted=target if change>=.20 or not a.units[:N].any() else None
        ids=[j for j in range(N) if p.eligible[signal,j]];reward=0.
        for k in range(INTERVAL):
            row=a.advance(wanted if k==0 else None)
            if self.with_reward:reward+=100*(row['log_return']-(float(np.log1p(np.mean(self.d.R[a.i,ids]))) if ids else 0.))
            if a.i>=a.end:break
        return self._obs(),float(reward),a.i>=a.end,False,{}


class Mean:
    def __init__(self,models):self.models=models
    def predict(self,obs,deterministic=True):
        return np.mean([np.clip(m.predict(obs,deterministic=True)[0],-1,1) for m in self.models],0),None


def play(data,policy,year,temp=4.,slip=.0005,last=None,equal=False):
    s,e=bounds(data.p,f'{year}-01-01',last or f'{year}-12-31');env=Env31(data,s,e,slip,temp=temp,reward=False);obs,_=env.reset()
    while env.account.i<e:obs,*_=env.step(np.zeros(N) if equal else policy.predict(obs,deterministic=True)[0])
    return env


def vscore(data,policy,years,temp):
    st=[statistics(play(data,policy,y,temp).account.frame()) for y in years]
    return float(np.mean([s['excess_sharpe'] for s in st])),float(np.mean([s['total_return'] for s in st]))


class Checkpoints(BaseCallback):
    def __init__(self,data,out,years,every,steps):
        super().__init__();self.d=data;self.out=out;self.years=years;self.rows=[]
        self.grid=sorted(set(range(every,steps+1,every)));self.k=0
    def _on_step(self):
        while self.k<len(self.grid) and self.num_timesteps>=self.grid[self.k]:
            self.k+=1;step=int(self.num_timesteps);path=self.out/f'ckpt_{step}.zip';self.model.save(path)
            sh,ret=vscore(self.d,self.model,self.years,4.);self.rows.append(dict(step=step,valid_sharpe=sh,valid_return=ret))
            pd.DataFrame(self.rows).to_csv(self.out/'validation_curve.csv',index=False)
        return True


def train(out,algo,seed,year,steps=2000,every=250):
    torch.set_num_threads(1);out=Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);data=Data(f'{year-1}-12-31');a,b=bounds(data.p,'2015-01-01',f'{year-4}-12-31')
    # normalization of stock/market features: refit on this fold's TRAIN period only
    x=data.stock[a:b+1].reshape(-1,data.stock.shape[-1]);mask=data.p.eligible[a:b+1,:N].reshape(-1)
    data.mean=x[mask].mean(0);data.std=np.maximum(x[mask].std(0),1e-6);data.mean[-1]=0;data.std[-1]=1
    m=data.p.market_features;data.mmean=m[a:b+1].mean(0);data.mstd=np.maximum(m[a:b+1].std(0),1e-6)
    np.savez(out/'normalization.npz',mean=data.mean,std=data.std,mmean=data.mmean,mstd=data.mstd)
    env=Env31(data,a,b,.0005,episode=252);model=create(algo,env,seed);cb=Checkpoints(data,out,[year-3,year-2,year-1],every,steps)
    t=time.monotonic();model.learn(total_timesteps=steps,callback=cb,progress_bar=False)
    write(out/'training.json',dict(algo=algo,seed=seed,fold=year,train=['2015-01-01',f'{year-4}-12-31'],validation=[year-3,year-2,year-1],steps=steps,seconds=time.monotonic()-t))
    print('done',algo,seed,year,flush=True)


def load(path,algo):return CLASSES[algo].load(path,device='cpu',**({'buffer_size':1} if algo!='ppo' else {}))


def fold_data(year):
    """Test-time data with the fold's own normalization."""
    return Data('2026-10-20')


def ensemble(algo,year,runs_dir='runs'):
    data=fold_data(year);paths=[]
    for s in SEEDS:
        d=Path(runs_dir)/f'{PREFIX}_{algo}_seed{s}_y{year}_{TAG}_20261105';v=pd.read_csv(d/'validation_curve.csv').sort_values(['valid_sharpe','valid_return'],ascending=False)
        paths+=[d/f'ckpt_{int(st)}.zip' for st in v.step.head(2)]
    z=np.load(Path(runs_dir)/f'{PREFIX}_{algo}_seed0_y{year}_{TAG}_20261105'/'normalization.npz');data.mean,data.std,data.mmean,data.mstd=z['mean'],z['std'],z['mmean'],z['mstd']
    pol=Mean([load(p,algo) for p in paths]);val=[year-3,year-2,year-1]
    temps={t:vscore(data,pol,val,t) for t in TEMPS};temp=max(temps,key=lambda t:temps[t])
    return data,pol,temp,temps,[str(p) for p in paths]


def evaluate(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[];sel={}
    for algo in ['ppo','sac','td3']:
        for year in (2023,2024,2025,2026):
            data,pol,temp,temps,paths=ensemble(algo,year);sel[f'{algo}_{year}']=dict(temperature=temp,validation={str(k):v for k,v in temps.items()},actors=paths)
            for slip in [.0005,.001]:
                env=play(data,pol,year,temp,slip,'2026-10-20' if year==2026 else None);f=env.account.frame()
                rows.append(dict(policy=algo,year=year,slippage=slip,temperature=temp,**statistics(f),stock=float(f.stock_opening_exposure.iloc[1:].mean())))
            print(algo,year,'temp',temp,flush=True)
    data=fold_data(2026)
    for year in (2023,2024,2025,2026):
        for slip in [.0005,.001]:
            f=play(data,None,year,4.,slip,'2026-10-20' if year==2026 else None,equal=True).account.frame()
            rows.append(dict(policy='equal31',year=year,slippage=slip,**statistics(f),stock=float(f.stock_opening_exposure.iloc[1:].mean())))
    r=pd.DataFrame(rows);r.to_csv(out/'annual.csv',index=False);(out/'selection.json').write_text(json.dumps(sel,indent=1),encoding='utf8')
    g=r.groupby(['policy','slippage'])[['total_return','excess_sharpe','max_drawdown','stock']].mean().reset_index();g.to_csv(out/'summary.csv',index=False)
    pd.set_option('display.width',200);print(g.round(4).to_string(index=False))
    print(r[r.slippage==.0005].pivot(index='year',columns='policy',values='total_return').mul(100).round(1).to_string())


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train');t.add_argument('--out',type=Path,required=True);t.add_argument('--algo',choices=list(CLASSES),required=True)
    t.add_argument('--seed',type=int,default=0);t.add_argument('--year',type=int,required=True)
    e=sub.add_parser('evaluate');e.add_argument('--out',type=Path,required=True)
    x=a.parse_args()
    if x.cmd=='train':train(x.out,x.algo,x.seed,x.year)
    else:evaluate(x.out)
