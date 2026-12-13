"""Run: PYTHONPATH=. python research/short_horizon/conc31_fold2026_valtest.py results/top6_deployed_validation_test.csv
Deployed top-6 ensembles (fold 2026, 16 seeds x 2 ckpt) on validation years 2023-2025 and test 2026 (to 20.10)."""
import json, sys
import pandas as pd
from research.short_horizon import server31 as s
from research.short_horizon.continuous_allocator import statistics
s.TOPK=6; s.PREFIX='conc31'; s.TAG='16k'; s.SEEDS=tuple(range(16))
man=json.load(open('models/top6_20261106/manifest.json'))
rows=[]
for algo in ('sac','ppo','td3'):
    data,pol,temp,temps,paths=s.ensemble(algo,2026)
    print(algo,'temp',temp,'manifest',man['agents'][algo]['temperature'],flush=True)
    for y in (2023,2024,2025,2026):
        f=s.play(data,pol,y,temp,.0005,'2026-10-20' if y==2026 else None).account.frame()
        rows.append(dict(policy=algo,year=y,temp=temp,**statistics(f)));print(rows[-1],flush=True)
data=s.fold_data(2026)
for y in (2023,2024,2025,2026):
    s.TOPK=None  # equal weights of ALL available stocks of the 31, not of the first six tickers
    f=s.play(data,None,y,4.,.0005,'2026-10-20' if y==2026 else None,equal=True).account.frame()
    s.TOPK=6
    rows.append(dict(policy='equal31',year=y,**statistics(f)))
pd.DataFrame(rows).to_csv(sys.argv[1],index=False);print('done')
