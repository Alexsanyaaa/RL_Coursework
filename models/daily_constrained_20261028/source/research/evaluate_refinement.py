"""Evaluate bounded refinement on validation, lock decisions, then report known2026."""
import argparse
from copy import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .checksum import sha256
from .context import fold
from .execution_probe import run_case
from .io import atomic_csv, atomic_json
from .panel import ROOT, load_panel
from .policies import Prior, daily_controller
from .replay_refinement import MeanController, load_model


def collect_candidates(run, mode, algorithm, seeds):
    prior = Prior(algorithm)
    policies, rows, components = [], [], []
    for seed in seeds:
        folder=run/mode/algorithm/f'seed{seed}'
        completed=json.loads((folder/'completed.json').read_text(encoding='utf8'))
        start=json.loads((folder/'start.json').read_text(encoding='utf8'))
        history=json.loads((folder/'validation_history.json').read_text(encoding='utf8'))
        step=completed['best_trained_step']
        path=folder/f'model_{step}.zip'
        policies.append(load_model(algorithm,path))
        trained=next(x for x in history if x['step']==step)
        before=pd.DataFrame(start['initial_validation']).set_index(['year','scenario'])
        after=pd.DataFrame(trained['metrics']).set_index(['year','scenario']).loc[before.index]
        rows.append(dict(seed=seed,delta_return=float((after.total_return-before.total_return).mean()),
            delta_sharpe=float((after.excess_sharpe-before.excess_sharpe).mean()),
            delta_max_drawdown=float((after.max_drawdown-before.max_drawdown).mean())))
        components.append(dict(seed=seed,step=step,path=str(path.relative_to(ROOT)),sha256=sha256(path)))
    if mode=='daily':
        return prior,MeanController(policies),rows,components
    updated=copy(prior)
    by_seed=dict(zip(seeds,policies))
    updated.actors=[by_seed[item['seed']] if item['seed'] in by_seed and item['file'].endswith('rank0.npz') else actor
                    for actor,item in zip(prior.actors,prior.definition['actors'])]
    return updated,None,rows,components


def decision(frame,seed_rows):
    keys=['year','scenario']
    before=frame[frame.variant=='current'].set_index(keys)
    after=frame[frame.variant=='refined'].set_index(keys).loc[before.index]
    delta_return=float((after.total_return-before.total_return).mean())
    delta_sharpe=float((after.excess_sharpe-before.excess_sharpe).mean())
    delta_dd=float((after.max_drawdown-before.max_drawdown).mean())
    wins=sum(x['delta_return']>0 and x['delta_sharpe']>0 for x in seed_rows)
    eligible=bool(delta_return>=0 and delta_sharpe>=.03 and delta_dd<=.03)
    return dict(delta_return=delta_return,delta_sharpe=delta_sharpe,delta_max_drawdown=delta_dd,
        seeds_improving_both=wins,seed_count=len(seed_rows),
        ensemble_passes=eligible,continuation_allowed=bool(eligible and len(seed_rows)==4 and wins>=3),
        selected='refined' if eligible and len(seed_rows)==4 and wins>=3 else 'current',promoted=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args()
    args.run=args.run.resolve()
    if args.out.exists():
        parser.error('Use a new output directory')
    protocol=json.loads((args.run/'protocol.json').read_text(encoding='utf8'))
    torch.set_num_threads(1)
    p=load_panel()
    ctx=fold(p,2026)
    deadline=time.time()+args.max_seconds
    pairs={}
    for mode in protocol['modes']:
        for algorithm in protocol['algorithms']:
            if not all((args.run/mode/algorithm/f'seed{s}/completed.json').is_file() for s in protocol['seeds']):
                raise ValueError(f'Incomplete matched seed set: {mode}/{algorithm}')
            pairs[(mode,algorithm)]=collect_candidates(args.run,mode,algorithm,protocol['seeds'])
    atomic_json(args.out/'protocol.json',dict(source_protocol_sha256=sha256(args.run/'protocol.json'),
        train=protocol['training'],validation=[2023,2024,2025],diagnostics=[2026],
        selection_rule=protocol['selection'],live_modified=False,independent_future_evidence=False))
    rows=[]
    decisions=[]
    for years in ([2023,2024,2025],[2026]):
        for (mode,algorithm),(prior,controller,seed_rows,components) in pairs.items():
            multiplier=.5 if mode=='daily' and algorithm=='td3' else 1.
            old_prior=Prior(algorithm)
            old_controller=daily_controller(algorithm) if mode=='daily' else None
            for variant,stock,timing in [('current',old_prior,old_controller),('refined',prior,controller)]:
                for year in years:
                    for scenario,slip in [('base',.0005),('stress',.001)]:
                        log,m=run_case(p,ctx,stock,timing,year,mode,multiplier,slip,deadline,
                                       preserve_initial_funding=True)
                        rows.append(dict(algorithm=algorithm,strategy=mode,variant=variant,year=year,scenario=scenario,**m))
                        atomic_csv(log,args.out/f'{algorithm}_{mode}_{variant}_{year}_{scenario}.csv')
            if years==[2023,2024,2025]:
                frame=pd.DataFrame(rows)
                d=decision(frame[(frame.algorithm==algorithm)&(frame.strategy==mode)],seed_rows)
                decisions.append(dict(algorithm=algorithm,strategy=mode,**d,seed_effects=seed_rows,components=components))
            atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
            print(mode,algorithm,years,'done',flush=True)
        if years==[2023,2024,2025]:
            atomic_json(args.out/'selection.json',decisions)
    for baseline in ['buy_hold','equal21','momentum63']:
        for year in [2023,2024,2025,2026]:
            for scenario,slip in [('base',.0005),('stress',.001)]:
                log,m=run_case(p,ctx,None,None,year,baseline,1.,slip,deadline,baseline=baseline)
                rows.append(dict(algorithm='baseline',strategy=baseline,variant=baseline,year=year,scenario=scenario,**m))
                atomic_csv(log,args.out/f'baseline_{baseline}_{year}_{scenario}.csv')
    atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
    atomic_json(args.out/'completed.json',dict(cases=len(rows),selection_sha256=sha256(args.out/'selection.json'),live_modified=False))


if __name__=='__main__':
    main()
