"""16k ensembles of 16 seeds for PPO, SAC, TD3: softmax top-6 vs equal top-6.

Protocol: prompts/concentrated31_equal_top6_20261106.json (test is on PPO and TD3; SAC shown for the side-by-side table).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from . import conc31_play as c

s=c.s;s.SEEDS=tuple(range(16));OUT=Path('runs/conc31_equal_top6_20261106')


def main():
    OUT.mkdir(parents=True,exist_ok=False);rows=[]
    for algo in ('ppo','td3','sac'):
        for year in (2023,2024,2025,2026):
            data,pol,temp,_,_=s.ensemble(algo,year)
            for rule,cfg in (('softmax',dict(c.BASE,temp=temp)),('equal',dict(c.BASE,temp=temp,weighting='equal'))):
                val=float(np.mean([c.play(data,pol,y,cfg)['excess_sharpe'] for y in (year-3,year-2,year-1)]))
                for slip in (.0005,.001):rows.append(dict(algo=algo,year=year,rule=rule,slippage=slip,valid_sharpe=val,**c.play(data,pol,year,cfg,slip)))
            print(algo,year,flush=True)
    r=pd.DataFrame(rows);r.to_csv(OUT/'annual.csv',index=False);pd.set_option('display.width',200)
    print(r.groupby(['algo','rule','slippage'])[['total_return','excess_sharpe','max_drawdown','valid_sharpe']].mean().round(4).to_string())
    print(r[r.slippage==.0005].pivot_table(index='year',columns=['algo','rule'],values='total_return').mul(100).round(1).to_string())


if __name__=='__main__':main()
