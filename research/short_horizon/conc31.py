"""Concentrated (top-6 of 31) variant of the server recipe; protocol prompts/concentrated31_20261105.json.

python -m research.short_horizon.conc31 train ALGO SEED YEAR
python -m research.short_horizon.conc31 evaluate
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import server31 as s
from .continuous_allocator import statistics

s.TOPK=6;s.PREFIX='conc31';s.SEEDS=tuple(range(8))
YEARS=(2023,2024,2025,2026)


def evaluate(out='runs/conc31_eval_2k_20261105'):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[];sel={}
    for algo in ['ppo','sac','td3']:
        for year in YEARS:
            data,pol,temp,temps,paths=s.ensemble(algo,year);sel[f'{algo}_{year}']=dict(temperature=temp,actors=paths)
            last='2026-10-20' if year==2026 else None
            for slip in [.0005,.001]:
                f=s.play(data,pol,year,temp,slip,last).account.frame()
                rows.append(dict(policy=algo,member='ensemble',year=year,slippage=slip,**statistics(f),stock=float(f.stock_opening_exposure.iloc[1:].mean())))
            for seed in s.SEEDS:  # single seed: its best validation checkpoint, temperature 4
                d=Path('runs')/f'conc31_{algo}_seed{seed}_y{year}_2k_20261105';v=pd.read_csv(d/'validation_curve.csv').sort_values(['valid_sharpe','valid_return'],ascending=False)
                m=s.load(d/f'ckpt_{int(v.step.iloc[0])}.zip',algo)
                f=s.play(data,m,year,4.,.0005,last).account.frame()
                rows.append(dict(policy=algo,member=f'seed{seed}',year=year,slippage=.0005,**statistics(f)))
            print(algo,year,flush=True)
    data=s.fold_data(2026)
    for year in YEARS:
        for slip in [.0005,.001]:
            s.TOPK=None;f=s.play(data,None,year,4.,slip,'2026-10-20' if year==2026 else None,equal=True).account.frame();s.TOPK=6
            rows.append(dict(policy='equal31',member='control',year=year,slippage=slip,**statistics(f)))
    r=pd.DataFrame(rows);r.to_csv(out/'annual.csv',index=False);(out/'selection.json').write_text(json.dumps(sel,indent=1),encoding='utf8')
    e=r[r.member.isin(['ensemble','control'])].groupby(['policy','slippage'])[['total_return','excess_sharpe','max_drawdown']].mean()
    ss=r[r.member.str.startswith('seed')].groupby(['policy','member']).excess_sharpe.mean().unstack()
    pd.set_option('display.width',200);print(e.round(4).to_string());print(ss.round(3).to_string())
    print(r[(r.slippage==.0005)&r.member.isin(['ensemble','control'])].pivot(index='year',columns='policy',values='total_return').mul(100).round(1).to_string())


if __name__=='__main__':
    if sys.argv[1]=='train':
        algo,seed,year=sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
        steps=int(sys.argv[5]) if len(sys.argv)>5 else 2000;every=int(sys.argv[6]) if len(sys.argv)>6 else 250
        tag='2k' if steps==2000 else f'{steps//1000}k'
        s.train(f'runs/conc31_{algo}_seed{seed}_y{year}_{tag}_20261105',algo,seed,year,steps,every)
    else:evaluate()
