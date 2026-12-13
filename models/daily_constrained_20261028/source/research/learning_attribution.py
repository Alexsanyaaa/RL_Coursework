"""Bounded, no-training ablation of existing learned weights at matched execution/funds."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from .checksum import sha256
from .context import fold
from .execution_probe import initial_policies, run_case
from .fund_parking_probe import ParkingAccount, fund_panel
from .io import atomic_csv, atomic_json
from .panel import ROOT, load_panel
from .policies import Prior, daily_controller


def effects(frame):
    """Sequential attribution: stock training first, then controller training."""
    rows=[]
    keys=['year','scenario']
    for asset in ['TMON','TGLD']:
        for algorithm in ['ppo','sac','td3']:
            for mode in ['daily','periodic21']:
                sub=frame[(frame.cash_asset==asset)&(frame.algorithm==algorithm)&(frame.strategy==mode)]
                initial=sub[sub.variant=='initial_weights'].set_index(keys)
                stocks=sub[sub.variant=='trained_stocks'].set_index(keys).loc[initial.index]
                final=(sub[sub.variant=='trained_both'].set_index(keys).loc[initial.index]
                       if mode=='daily' else stocks)
                for scope,years in [('mean2023_2026',[2023,2024,2025,2026]),('validation',[2023,2024,2025]),('known2026',[2026])]:
                    for scenario in ['base','stress']:
                        select=initial.index.get_level_values('year').isin(years)&(initial.index.get_level_values('scenario')==scenario)
                        a,b,c=initial[select],stocks[select],final[select]
                        rows.append(dict(algorithm=algorithm,strategy=mode,cash_asset=asset,scope=scope,scenario=scenario,
                            initial_return=float(a.total_return.mean()),stock_trained_return=float(b.total_return.mean()),
                            full_return=float(c.total_return.mean()),
                            stock_training_delta_return=float((b.total_return-a.total_return).mean()),
                            controller_training_delta_return=float((c.total_return-b.total_return).mean()),
                            total_training_delta_return=float((c.total_return-a.total_return).mean()),
                            initial_sharpe=float(a.excess_sharpe.mean()),full_sharpe=float(c.excess_sharpe.mean()),
                            delta_sharpe=float((c.excess_sharpe-a.excess_sharpe).mean()),
                            initial_mean_annual_mdd=float(a.max_drawdown.mean()),full_mean_annual_mdd=float(c.max_drawdown.mean()),
                            initial_worst_annual_mdd=float(a.max_drawdown.max()),full_worst_annual_mdd=float(c.max_drawdown.max()),
                            full_stock_pnl_rub=float(c.stock_net_pnl_rub.mean()),full_fund_pnl_rub=float(c.fund_net_pnl_rub.mean()),
                            mean_stock_exposure=float(c.mean_stock_exposure.mean())))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    torch.set_num_threads(1)
    atomic_json(args.out/'protocol.json',dict(
        hypothesis='Measure differences from training while holding fund, execution, dates and costs fixed',
        algorithms=['ppo','sac','td3'],modes=['daily','periodic21'],funds=['TMON','TGLD'],years=[2023,2024,2025,2026],
        training='none; archived initial weights versus selected learned weights, same2026 cohort',
        daily='Initial stock ensemble+initial fixed controller; trained stock ensemble+same initial controller; trained stocks+trained controller',
        periodic21='Initial stock actors versus selected trained stock actors, same manifest temperature and gate',
        execution='Same preceding local execution: TD3 daily multiplier0.5 after first purchase; all other multipliers1.0',
        initial_ensemble='Four initial seeds; duplication to two identical checkpoints per seed leaves the mean unchanged',
        attribution='Sequential conditional effects: stock training under fixed controller, then controller training under trained stocks. '
            'Order-dependent interaction allocation, not a universal causal decomposition or share of gross profits.',
        limits='Known historical windows; stock/controller checkpoint selection used2023-2025. '
            'Random initial neural policies are not a competitive non-ML baseline. Fund selection and manual execution improvements excluded from ML delta. '
            'Independent future validation remains necessary.',
        code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'research').glob('*.py')},
        models_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'models').rglob('manifest.json')},
        data_sha256=sha256(ROOT/'data/panel.npz'),live_modified=False))
    for source in (ROOT/'research').glob('*.py'):
        dest=args.out/'source/research'/source.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
    deadline=time.time()+args.max_seconds
    base=load_panel()
    ctx=fold(base,2026)
    panels={s:fund_panel(base,s) for s in ['TMON','TGLD']}
    policies={}
    for algorithm in ['ppo','sac','td3']:
        trained=Prior(algorithm)
        initial,controller0=initial_policies(algorithm,trained)
        policies[algorithm]=(trained,initial,controller0,daily_controller(algorithm))
    rows=[]
    for asset,p in panels.items():
        for algorithm,(trained,initial,controller0,controller1) in policies.items():
            for mode in ['daily','periodic21']:
                cases=[('initial_weights',initial,controller0),('trained_stocks',trained,controller0)]
                if mode=='daily':
                    cases.append(('trained_both',trained,controller1))
                for variant,prior,controller in cases:
                    for year in [2023,2024,2025,2026]:
                        for scenario,slip in [('base',.0005),('stress',.001)]:
                            log,m=run_case(p,ctx,prior,controller,year,mode,
                                .5 if algorithm=='td3' and mode=='daily' else 1.,slip,deadline,
                                preserve_initial_funding=True,account_class=ParkingAccount)
                            m.update({key:float(log[key].sum()) for key in ['fund_net_pnl_rub','stock_net_pnl_rub']})
                            rows.append(dict(algorithm=algorithm,strategy=mode,cash_asset=asset,variant=variant,
                                             year=year,scenario=scenario,**m))
                            atomic_csv(log,args.out/f'{asset}_{algorithm}_{mode}_{variant}_{year}_{scenario}.csv')
                atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
                print(asset,algorithm,mode,'done',flush=True)
    summary=effects(pd.DataFrame(rows))
    if not np.allclose(summary.stock_training_delta_return+summary.controller_training_delta_return,
                       summary.total_training_delta_return,rtol=0,atol=1e-12):
        raise ValueError('Sequential learning attribution does not sum to total effect')
    atomic_csv(summary,args.out/'effects.csv')
    atomic_json(args.out/'completed.json',dict(cases=len(rows),live_modified=False,models_trained=0))


if __name__=='__main__':
    main()
