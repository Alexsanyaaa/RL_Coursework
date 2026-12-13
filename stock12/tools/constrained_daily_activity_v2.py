"""Causal same-open cash fallback and action-vs-hold ablation for daily agents."""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stock12.actions import decide,market_reference
from stock12.base_account import Costs,TRADER
from stock12.checksum import sha256
from stock12.context import fold
from stock12.features import ISSUER,LiquidCashView
from stock12.fund_parking_probe import ParkingAccount,fund_panel
from stock12.io import atomic_csv,atomic_json
from stock12.metrics import summarize
from stock12.panel import ROOT,load_panel
from stock12.policies import Prior,daily_controller
from stock12.replay_refinement import load_model
from stock12.tools.constrained_daily_ensemble import MeanAction
from stock12.tools.daily_cash_guard import cash_guard_target,lot_aware_proposal,protect_unavailable_fund
from stock12.tools.daily_stock_guard import guarded_target,is_bear


class OpenSweepAccount(ParkingAccount):
    """Execute fallback buys at current open when fund sweeping left excessive cash.

    Candidate stocks/ranking are fixed at the preceding close; actual opening
    prices, trading availability and whole lots are used only for execution.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.cash_fallback=np.zeros(12);self.cash_fallback_orders=0
        self._force_parking=False

    def advance(self,weights=None):
        # Payments can arrive on a hold day after the signal. Trigger a parking-only
        # pass after those payments, without resetting or rebalancing stock lots.
        self._force_parking=weights is None and not self.halted
        try:return super().advance(np.zeros(len(self.units)) if self._force_parking else weights)
        finally:self._force_parking=False

    def _execute(self,target,prices,tradable):
        opening=self.i<self._fill_day and not self.halted
        previous=self._parking_only
        if opening and self._force_parking:self._parking_only=True
        try:result=np.asarray(super()._execute(target,prices,tradable),float)
        finally:self._parking_only=previous
        if not opening:return tuple(result)
        equity=self.equity(prices)
        if equity<=0 or self.cash/equity<=.05:return tuple(result)
        ids=[j for j in range(12) if self.cash_fallback[j]>0 and self.p.eligible[self.i,j] and tradable[j] and prices[j]>0]
        ids.sort(key=lambda j:(-self.cash_fallback[j],j))
        units=self.units.copy();budget=max(0.,self.cash-.04*equity)
        for j in ids:
            group=ISSUER.get(self.p.tickers[j],self.p.tickers[j])
            group_value=sum(units[k]*prices[k] for k in range(12) if ISSUER.get(self.p.tickers[k],self.p.tickers[k])==group)
            allowance=max(0.,.4*equity-group_value)
            lot=self.p.lots[j];fill=prices[j]*(1+self.costs.slippage)
            one=lot*fill*(1+self.costs.commission)
            n=min(math.floor(budget/one),math.floor(allowance/(lot*prices[j])))
            if n>0:units[j]+=n*lot;budget-=n*one
        if np.any(units!=self.units):
            extra=self._fill(units,prices,tradable);result+=extra;self.cash_fallback_orders+=int(extra[3])
        self._opening_units=self.units.copy();self._opening_equity=self.equity(prices)
        return tuple(result)


class HoldAfterFirst:
    """Keep first action, then request hold; same mandatory stock and cash guards."""
    def __init__(self,policy):self.policy=policy;self.calls=0
    def predict(self,obs,deterministic=True):
        self.calls+=1
        if self.calls==1:return self.policy.predict(obs,deterministic=True)
        return np.array([-1.,0.],np.float32),None


def replay(p,ctx,prior,policy,year,slip,algorithm,deadline,tariff=TRADER):
    start,end=p.period(year)
    if start<ctx['end']:raise ValueError('Training overlaps evaluation')
    a=OpenSweepAccount(p,start,end,Costs(capital=100000,slippage=slip,**tariff),universal=False,parking=True)
    reference=market_reference(p);rows=[];funded=False
    while a.i<end:
        if time.time()>deadline:raise TimeoutError('Activity replay bounded stop')
        obs,proposal=prior.state(a,ctx['scale']);action,_=policy.predict(obs,deterministic=True)
        current=LiquidCashView(a).weights();wanted=decide(LiquidCashView(a),proposal,action)
        if wanted is not None and algorithm=='td3' and funded:wanted=current+.5*(wanted-current)
        bear=is_bear(reference,a.i);wanted,stock_guard,_=guarded_target(current,proposal,wanted,bear)
        eq=a.equity(p.closes[a.i]);cash=a.cash/eq;liquid=lot_aware_proposal(p,a.i,proposal,eq)
        fund_guard=False
        if not p.tradable[a.i,-1]:
            fund=a.units[-1]*p.closes[a.i,-1]/eq
            wanted,fund_guard=protect_unavailable_fund(current,liquid,wanted,fund,a.receivable/eq)
        if cash>.05 and current[:-1].sum()<.2 and liquid.sum()>0:
            wanted,cash_guard=cash_guard_target(current,liquid,None,cash)
        else:wanted,cash_guard=cash_guard_target(current,liquid,wanted,cash)
        # Fix the candidate ranks before seeing tomorrow's actual opening.
        a.cash_fallback=liquid[:12].copy();before=a.cash_fallback_orders;signal=str(p.dates[a.i])
        a.advance(wanted);funded=funded or bool(np.any(a.units[:-1]>0))
        rows.append(dict(signal_date=signal,bearish=bear,stock_guard=stock_guard,cash_guard=cash_guard,
            fund_guard=fund_guard,open_sweep_orders=a.cash_fallback_orders-before,learned_hold=bool(action[0]<=0)))
    log=a.frame()
    for key in rows[0]:log[key]=[np.nan]+[r[key] for r in rows]
    log['regime']='all';d=log.iloc[1:];operational=d.iloc[:-1];cash=operational.cash/operational.equity
    if d.cash.min()<-1e-6 or d.borrow.abs().max()>1e-9 or d.attribution_error.abs().max()>1e-6:
        raise ValueError('Activity ledger invalid')
    m=summarize(log)
    m.update(mean_stock_exposure=float(d.stock_opening_exposure.mean()),mean_fund_exposure=float(d.fund_opening_exposure.mean()),
        mean_cash_fraction=float(cash.mean()),max_cash_fraction=float(cash.max()),days_cash_above_5=int((cash>.05+1e-9).sum()),
        stock_orders=int(d.stock_orders.sum()),stock_order_days=int((d.stock_orders>0).sum()),
        hold_days=int(d.learned_hold.sum()),stock_guard_days=int(d.stock_guard.sum()),
        open_sweep_orders=int(d.open_sweep_orders.sum()),max_attribution_error=float(d.attribution_error.abs().max()))
    return log,m


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-seconds',type=int,default=240);args=parser.parse_args();torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=False);deadline=time.time()+args.max_seconds
    trained=ROOT/'models/daily_constrained_20261028'
    sources=[Path(__file__),ROOT/'stock12/tools/constrained_daily_ensemble.py',ROOT/'stock12/tools/daily_cash_guard.py',
        ROOT/'stock12/tools/daily_stock_guard.py',*list((ROOT/'stock12').glob('*.py'))]
    atomic_json(args.out/'protocol.json',dict(
        experiment='Post-pilot causal execution fallback after observed >5% cash; same treatment and baseline for all algorithms',
        fallback='After normal next-open fills, including new dividend cash on hold days, if cash/equity>5%, buy available lots ranked at prior close to target 4% cash; 40% issuer ceiling; execution prices and availability observed only at open; if no fills possible record failure',
        variants=['initial','ensemble','same_ensemble_first_action_then_hold'],
        controls='Hold variant uses the same initial decision, then requests hold every session; stock/cash guards remain active and may trade, hence it is a constrained hold control, not the IMOEX buy-and-hold benchmark.',
        criterion='Report each year 2023-2026 and arithmetic mean, 2026 through October20. No tuning based on 2026. All years known and not independent. Require R and Sharpe improve against both initial and constrained hold on 2023-2025 at both slippages; 3/4 underlying seeds win both vs initial; worst annual MDD deterioration <=3pp; mean stocks >=60%; zero cash>5% at close in both scenarios.',
        costs='Trader tariff: stocks 0.05% + 39 RUB/month (390 RUB for 10 accounts), TGLD 0%, slippage 5/10bp, 100k each year, actual whole lots; no shorts or borrowing. No futures. (Trained with the Investor tariff 0.3%.)',
        model_sha256={f'{a}/seed{s}':sha256(trained/a/f'seed{s}/trained.zip') for a in ('ppo','sac','td3') for s in range(4)},panel_sha256=sha256(ROOT/'data/panel.npz'),
        tgld_sha256=sha256(ROOT/'data/funds_snapshot_20261026/TGLD.csv'),
        code_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},server_contacted=False,promoted=False))
    for path in sources:
        target=args.out/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    p=fund_panel(load_panel(),'TGLD');ctx=fold(p,2026);rows=[]
    for algo in ('ppo','sac','td3'):
        prior=Prior(algo,2026);initial=daily_controller(algo)
        actors=[load_model(algo,trained/algo/f'seed{s}/trained.zip') for s in range(4)]
        ensemble=MeanAction(actors)
        for year in (2023,2024,2025,2026):
            for scenario,slip in (('base',.0005),('stress',.001)):
                for variant in ('initial','ensemble','same_ensemble_first_action_then_hold'):
                    policy=initial if variant=='initial' else ensemble if variant=='ensemble' else HoldAfterFirst(ensemble)
                    log,m=replay(p,ctx,prior,policy,year,slip,algo,deadline)
                    atomic_csv(log,args.out/f'{algo}_{variant}_{year}_{scenario}.csv')
                    rows.append(dict(algorithm=algo,variant=variant,year=year,scenario=scenario,**m))
        atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv');print(algo,'complete',flush=True)
    atomic_json(args.out/'completed.json',dict(cases=len(rows),server_contacted=False,promoted=False))


if __name__=='__main__':main()
