"""One decision of the three ensembles on the last snapshot date, no orders.  Prints targets and peak memory.

python -m research.forward_conc31.dry_run PACKAGE_DIR SNAPSHOT_DIR
"""
import json
import sys
import numpy as np
from .snapshot import load
from .decision import Agent,Features


def peak_mib():
    try:
        import resource;return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    except ImportError:return float('nan')


def main(package,snapshot):
    p=load(snapshot);agents={a:Agent(package,a) for a in ('sac','ppo','td3')};f=Features(p,agents['sac'].rules);i=len(p.dates)-1
    state=dict(weights=np.r_[np.zeros(31),1.],nav=1e5,peak=1e5,holds_stocks=False);out={}
    for a,ag in agents.items():
        d=ag.decide(p,f,i,state);out[a]={p.tickers[j]:round(float(d['target'][j]),6) for j in np.flatnonzero(d['target']>0)}
    print(json.dumps(dict(date=str(p.dates[i]),targets=out,torch='torch' in sys.modules,peak_mib=peak_mib()),ensure_ascii=False))


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
