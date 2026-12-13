"""Export the 16k concentrated ensembles (16 seeds x 2 best validation checkpoints) of one fold to NumPy.

python -m research.forward_conc31.export --out runs/forward_conc31_package_20261106 [--fold 2026]
Fold 2026 = trained 2015-2022, validated 2023-2025 (the newest models).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from research.checksum import sha256
from research.forward_weekly.export import actor_arrays
from research.short_horizon import conc31_play as c

s=c.s;s.SEEDS=tuple(range(16))


def run(out,fold=2026):
    out=Path(out);(out/'actors').mkdir(parents=True,exist_ok=False);manifest=dict(fold=fold,agents={},files={},sources={})
    for algo in ('sac','ppo','td3'):
        data,pol,temp,temps,paths=s.ensemble(algo,fold);names=[]
        for k,(m,src) in enumerate(zip(pol.models,paths)):
            dest=out/'actors'/f'{algo}_{k:02d}.npz';np.savez(dest,kind=algo,**actor_arrays(m,algo))
            names.append(dest.name);manifest['files'][dest.name]=sha256(dest);manifest['sources'][src]=sha256(Path(src))
        manifest['agents'][algo]=dict(temperature=temp,validation={str(k):v for k,v in temps.items()},actors=names)
        print(algo,'temp',temp,len(names),flush=True)
    np.savez(out/'normalization.npz',mean=data.mean,std=data.std,mmean=data.mmean,mstd=data.mstd)
    manifest['files']['normalization.npz']=sha256(out/'normalization.npz')
    manifest['rules']=dict(top_k=6,issuer_cap=.40,change_filter=.20,interval_sessions=21,tickers=list(data.p.tickers[:31]),
                           issuer={'SBERP':'SBER','TATNP':'TATN','RTKMP':'RTKM','SNGSP':'SNGS'},preferred=['SBERP','TATNP','RTKMP','SNGSP','TRNFP'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=1,ensure_ascii=False),encoding='utf8');return out


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);a.add_argument('--fold',type=int,default=2026)
    x=a.parse_args();run(x.out,x.fold)
