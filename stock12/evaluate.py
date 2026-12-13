"""Offline replay of frozen agents. No network calls or orders."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .actions import decide
from .context import fold
from .features import observation,decode,trade_target,LiquidCashView
from .fund import FundAccount
from .base_account import Costs,TRADER
from .metrics import summarize
from .panel import ROOT,load_panel
from .policies import Prior,daily_controller
from .io import atomic_csv,atomic_json


def replay(p,year,ctx,prior,strategy,controller=None,slip=.0005,parking=True,deadline=None,temperature=None,tariff=TRADER):
    start,end=p.period(year)
    if ctx['end']>start:raise ValueError('Training/normalization overlaps evaluation')
    p.fx_features=ctx['fx']
    a=FundAccount(p,start,end,Costs(capital=100000,slippage=slip,**tariff),universal=False,parking=parking)
    actions=[];holds=0;initial_units=None
    while a.i<end:
        if deadline and time.time()>=deadline:raise TimeoutError('Bounded offline replay stopped')
        wanted=None
        if strategy=='daily':
            obs,proposal=prior.state(a,ctx['scale'])
            action,_=controller.predict(obs,deterministic=True);actions.append(np.asarray(action))
            wanted=decide(LiquidCashView(a),proposal,action);holds+=int(wanted is None)
        elif strategy=='periodic21' and (a.i-start)%21==0:
            if controller is None:_,proposal=prior.state(a,ctx['scale'])
            else:
                action,_=controller.predict(observation(LiquidCashView(a),ctx['scale']),deterministic=True)
                proposal=decode(p,a.i,action,temperature or 3.)
            wanted=trade_target(LiquidCashView(a),proposal)
        elif strategy=='buy_hold' and a.i==start:
            wanted=np.zeros(len(p.tickers));ids=np.flatnonzero(p.eligible[a.i,:12])
            if len(ids):wanted[ids]=1/len(ids)
        a.advance(wanted)
        if strategy=='buy_hold' and a.i<end and not a.halted:
            if initial_units is None:initial_units=a.units[:-1].copy()
            else:np.testing.assert_array_equal(a.units[:-1],initial_units)
    log=a.frame();log['regime']='all';m=summarize(log);days=log.iloc[1:]
    if (days.cash<-1e-6).any() or (days.borrow>0).any() or days.attribution_error.abs().max()>1e-6:
        raise ValueError('Ledger does not reconcile or uses leverage')
    m.update(mean_stock_exposure=float(days.stock_opening_exposure.mean()),mean_fund_exposure=float(days.fund_opening_exposure.mean()),
        stock_orders=int(days.stock_orders.sum()),fund_orders=int(days.fund_orders.sum()),
        learned_hold_days=holds if strategy=='daily' else None,
        total_cost_rub=float(days[['commission','slippage','service','borrow']].sum().sum()))
    return log,m


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithms',nargs='+',choices=['ppo','sac','td3'],default=['ppo','sac','td3'])
    parser.add_argument('--strategies',nargs='+',choices=['daily','periodic21','buy_hold'],default=['daily','periodic21','buy_hold'])
    parser.add_argument('--years',nargs='+',type=int,default=[2023,2024,2025,2026])
    parser.add_argument('--forecast',type=int,choices=[2023,2024,2025,2026],default=2026)
    parser.add_argument('--cash-asset',choices=['cash','tmon'],default='tmon')
    parser.add_argument('--out',type=Path,default=ROOT/'runs/reproduce')
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args()
    if 'daily' in args.strategies and args.forecast!=2026:parser.error('Frozen daily controllers exist only for forecast2026')
    if min(args.years)<args.forecast-3:parser.error('Do not publish training-period years as evaluation')
    if (args.out/'completed.json').exists():parser.error('Completed output exists; use a new directory')
    deadline=time.time()+args.max_seconds;p=load_panel();ctx=fold(p,args.forecast);rows=[]
    atomic_json(args.out/'protocol.json',dict(algorithms=args.algorithms,strategies=args.strategies,years=args.years,
        forecast=args.forecast,cash_asset=args.cash_asset,capital_per_year=100000,live_modified=False,
        validation=ctx['validation'],independent_future_evidence=False))
    for algo in args.algorithms:
        prior=Prior(algo,args.forecast)
        controller=daily_controller(algo) if 'daily' in args.strategies else None
        for year in args.years:
            for scenario,slip in [('base',.0005),('stress',.001)]:
                for strategy in args.strategies:
                    if strategy=='buy_hold' and algo!=args.algorithms[0]:continue
                    log,m=replay(p,year,ctx,prior,strategy,controller if strategy=='daily' else None,
                        slip,args.cash_asset=='tmon',deadline)
                    label=algo if strategy!='buy_hold' else 'baseline'
                    rows.append(dict(algorithm=label,strategy=strategy,year=year,scenario=scenario,**m))
                    atomic_csv(log,args.out/f'{label}_{strategy}_{year}_{scenario}.csv')
                    atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
                    print(f'{label} {strategy} {year} {scenario}: return={m["total_return"]:+.2%}; Sharpe={m["excess_sharpe"]:+.3f}; DD={m["max_drawdown"]:.2%}',flush=True)
    atomic_json(args.out/'completed.json',dict(cases=len(rows),live_modified=False))


if __name__=='__main__':main()
