"""Replay with the NumPy package and with the research environment (SB3 ensembles); compare step by step.

python -m research.forward_conc31.verify --package runs/forward_conc31_package_20261106
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from research.production_expansion.env import bounds
from research.short_horizon import conc31_play as c
from .decision import Agent,Features,N

s=c.s;s.SEEDS=tuple(range(16))


class PackageEnv(s.Env31):
    def step_target(self,target,trade):
        a=self.account
        for k in range(s.INTERVAL):
            a.advance(target if (k==0 and trade) else None)
            if a.i>=a.end:break


def run(package,years=(2025,2026)):
    package=Path(package);rows=[];fold=2026
    for algo in ('sac','ppo','td3'):
        data,pol,temp,_,_=s.ensemble(algo,fold);ag=Agent(package,algo);feats=Features(data.p,ag.rules);p=data.p
        assert abs(ag.temp-temp)<1e-12
        for y in years:
            st,en=bounds(p,f'{y}-01-01','2026-10-20' if y==2026 else f'{y}-12-31')
            r=s.Env31(data,st,en,.0005,temp=temp,reward=False);ob,_=r.reset();q=PackageEnv(data,st,en,.0005,temp=temp,reward=False);q.reset();d=[]
            while r.account.i<en:
                i=r.account.i;a=q.account
                state=dict(weights=a.weights(),nav=a.equity(p.closes[a.i]),peak=a.peak,holds_stocks=bool(a.units[:N].any()))
                dec=ag.decide(p,feats,a.i,state);act=pol.predict(ob)[0];tr=s.decode(p,i,act,temp)
                d.append(dict(obs=float(np.abs(dec['observation']-ob).max()),score=float(np.abs(dec['scores']-act).max()),target=float(np.abs(dec['target']-tr).max())))
                ob=r.step(act)[0];q.step_target(dec['target'],dec['trade'])
            er=r.account.frame().equity.to_numpy();ep=q.account.frame().equity.to_numpy();d=pd.DataFrame(d)
            rows.append(dict(agent=algo,year=y,decisions=len(d),max_obs_diff=d.obs.max(),max_score_diff=d.score.max(),max_target_diff=d.target.max(),
                             final_equity_research=er[-1],final_equity_package=ep[-1],max_equity_diff_rub=float(np.abs(er-ep).max())))
            print(rows[-1],flush=True)
    out=pd.DataFrame(rows);out.to_csv(package/'verification.csv',index=False);return out


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--package',type=Path,required=True);run(a.parse_args().package)
