"""Daily stock guard with a causal fallback for cash balances above five percent."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC, TD3

from research.actions import decide, market_reference
from research.base_account import Costs
from research.checksum import sha256
from research.context import fold
from research.features import ISSUER, LiquidCashView
from research.fund_parking_probe import ParkingAccount, fund_panel
from research.io import atomic_csv, atomic_json
from research.metrics import summarize
from research.panel import ROOT, load_panel
from research.policies import Prior, daily_controller
from tools.daily_stock_guard import guarded_target, is_bear

CASH_LIMIT = .05
CASH_TARGET = .005


def lot_aware_proposal(panel, i, proposal, equity):
    """Pick up to five inexpensive lots, retaining model preference and issuer caps."""
    candidates=[j for j in range(12) if panel.eligible[i,j] and panel.closes[i,j]>0 and proposal[j]>0]
    affordable=[j for j in candidates if panel.closes[i,j]*panel.lots[j]<=.005*equity]
    ordered=sorted(affordable, key=lambda j: -proposal[j]) if len(affordable)>=3 else sorted(
        candidates,key=lambda j:panel.closes[i,j]*panel.lots[j])
    chosen=[];names=set()
    for j in ordered:
        name=ISSUER.get(panel.tickers[j],panel.tickers[j])
        if name not in names:
            chosen.append(j);names.add(name)
        if len(chosen)==5:break
    result=np.zeros(len(proposal))
    if not chosen:return result
    remaining=1.;free=list(chosen);cap=max(.4,1/len(chosen))
    while free:
        denom=sum(proposal[j] for j in free)
        over=[j for j in free if remaining*proposal[j]/denom>cap]
        if not over:
            for j in free:result[j]=remaining*proposal[j]/denom
            break
        for j in over:result[j]=cap;remaining-=cap;free.remove(j)
    return result


def cash_guard_target(current, proposal, desired, cash_fraction):
    """If observed cash exceeds 5%, direct excess to stocks, aiming at 0.5%.

    Signal uses observed cash only, not the next day's fund or stock availability.
    Real execution can fall short because of lots, price gaps or halted trading.
    """
    current=np.asarray(current,float)
    proposal=np.asarray(proposal,float)
    if not np.isfinite(cash_fraction) or cash_fraction < -1e-9:
        raise ValueError('Invalid cash fraction')
    if cash_fraction <= CASH_LIMIT:
        return desired,False
    target=current.copy() if desired is None else np.asarray(desired,float).copy()
    target[-1]=0.
    needed=min(1.,float(current[:-1].sum())+max(0.,float(cash_fraction)-CASH_TARGET))
    additional=needed-float(target[:-1].sum())
    if additional>1e-12 and proposal[:-1].sum()>1e-12:
        target[:-1]+=additional*proposal[:-1]/proposal[:-1].sum()
        return target,True
    return desired,False


def protect_unavailable_fund(current,proposal,desired,fund_fraction,receivable_fraction):
    """Avoid an observable cash surplus when the fund is unavailable at signal time."""
    target=np.asarray(current if desired is None else desired,float).copy()
    target[-1]=0.
    projected=max(0.,1.-fund_fraction-receivable_fraction-float(target[:-1].sum()))
    if projected<=CASH_LIMIT or proposal[:-1].sum()<=1e-12:return desired,False
    wanted=max(0.,min(1.,1.-fund_fraction-receivable_fraction-CASH_TARGET))
    delta=wanted-float(target[:-1].sum())
    if delta>0:
        target[:-1]+=delta*proposal[:-1]/proposal[:-1].sum()
        return target,True
    return desired,False


def replay(p,ctx,prior,controller,year,slip,algorithm,deadline):
    start,end=p.period(year)
    if start<ctx['end']:raise ValueError('Training overlaps evaluation')
    a=ParkingAccount(p,start,end,Costs(100000,.003,0,slip),universal=False,parking=True)
    reference=market_reference(p); rows=[]; funded=False
    while a.i<end:
        if time.time()>deadline:raise TimeoutError('Bounded cash guard replay stopped')
        obs,proposal=prior.state(a,ctx['scale'])
        action,_=controller.predict(obs,deterministic=True)
        current=LiquidCashView(a).weights()
        desired=decide(LiquidCashView(a),proposal,action)
        if desired is not None and algorithm=='td3' and funded:
            desired=current+.5*(desired-current)
        bearish=is_bear(reference,a.i)
        target,stock_guard,floor=guarded_target(current,proposal,desired,bearish)
        equity=a.equity(p.closes[a.i])
        if equity<=0:raise ValueError('Account not solvent')
        cash_fraction=a.cash/equity
        lot_proposal=lot_aware_proposal(p,a.i,proposal,equity)
        fund_guard=False
        if not p.tradable[a.i,-1]:
            fund_fraction=float(a.units[-1]*p.closes[a.i,-1]/equity)
            target,fund_guard=protect_unavailable_fund(current,lot_proposal,target,fund_fraction,a.receivable/equity)
        # On an almost empty stock account, avoid spreading a purchase over many
        # expensive lots: rounding all of them can leave more than 5% cash.
        if cash_fraction>CASH_LIMIT and current[:-1].sum()<.2 and lot_proposal.sum()>0:
            target,cash_guard=cash_guard_target(current,lot_proposal,None,cash_fraction)
        else:
            target,cash_guard=cash_guard_target(current,lot_proposal,target,cash_fraction)
        signal=str(p.dates[a.i])
        a.advance(target)
        funded=funded or bool(np.any(a.units[:-1]>0))
        rows.append(dict(signal_date=signal,bearish=bearish,target_floor=floor,
            cash_at_signal=cash_fraction,stock_guard_intervened=stock_guard,
            cash_guard_intervened=cash_guard,fund_unavailable_guard=fund_guard,learned_hold=bool(action[0]<=0)))
    log=a.frame()
    for key in rows[0]:log[key]=[np.nan]+[r[key] for r in rows]
    log['regime']='all';d=log.iloc[1:]
    if d.cash.min()<-1e-6 or d.borrow.abs().max()>1e-9 or d.attribution_error.abs().max()>1e-6:
        raise ValueError('Cash guard ledger invalid')
    # Last observation is an artificial year-end liquidation, not an operational
    # daily portfolio state; do not count its 100% cash as a policy violation.
    operational=d.iloc[:-1];cash=operational.cash/operational.equity
    m=summarize(log)
    m.update(mean_stock_exposure=float(d.stock_opening_exposure.mean()),
             mean_fund_exposure=float(d.fund_opening_exposure.mean()),mean_cash_fraction=float(cash.mean()),
             max_cash_fraction=float(cash.max()),days_cash_above_5=int((cash>.05+1e-9).sum()),
             days_under_50_stock=int((d.stock_opening_exposure<.5).sum()),
             cash_guard_days=int(d.cash_guard_intervened.sum()),stock_guard_days=int(d.stock_guard_intervened.sum()),
             stock_order_days=int((d.stock_orders>0).sum()),stock_orders=int(d.stock_orders.sum()),
             fund_orders=int(d.fund_orders.sum()),max_attribution_error=float(d.attribution_error.abs().max()))
    return log,m


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-seconds',type=int,default=180);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);deadline=time.time()+args.max_seconds
    prior_run=ROOT/'runs/daily_stock_guard_20261028'
    previous=json.loads((prior_run/'protocol.json').read_text(encoding='utf8'))
    for name,digest in previous['code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Previous source lock changed')
    for name,digest in previous['model_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Previous model lock changed')
    sources=[Path(__file__),ROOT/'tools/daily_stock_guard.py',*list((ROOT/'research').glob('*.py'))]
    atomic_json(args.out/'protocol.json',dict(
        user_requirement='Cash balances at most 5%; equities and fund balances tracked separately',
        cash_sweep='If observed close cash/equity > 5%, invest excess in up to five affordable distinct-issuer stocks ranked by model proposal, targeting 0.5% cash before costs/lots; if fund unavailable at signal, also block projected excess cash from a planned sale',
        limitation='No hard guarantee at next open: price gaps, stale signals, halted instruments, whole lots, receivables, missing available stocks, market closures, commissions, delayed fills and partial execution can leave >5% cash; mark all violations. Annual terminal liquidation is excluded from daily cash exposure statistics.',
        equity_rule='90% normal or 60% bearish target, as locked prior experiment',
        algorithms=['ppo','sac','td3'],variants=['trained','initial_controller'],
        validation=[2023,2024,2025],diagnostic=[2026],scenarios={'base':.0005,'stress':.001},
        comparison_parent='runs/daily_stock_guard_20261028',parent_protocol_sha256=sha256(prior_run/'protocol.json'),
        parent_comparison_sha256=sha256(prior_run/'comparison.csv'),panel_sha256=sha256(ROOT/'data/panel.npz'),
        tgld_candles_sha256=sha256(ROOT/'data/funds_snapshot_20261026/TGLD.csv'),
        code_sha256={x.relative_to(ROOT).as_posix():sha256(x) for x in sources},
        model_sha256=previous['model_sha256'],training='none',server_contacted=False,promoted=False))
    for source in sources:
        dst=args.out/'source'/source.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dst)
    p=fund_panel(load_panel(),'TGLD');ctx=fold(p,2026);rows=[]
    for algo in ('ppo','sac','td3'):
        prior=Prior(algo,2026);current=daily_controller(algo)
        cls={'ppo':PPO,'sac':SAC,'td3':TD3}[algo]
        initial=cls.load(ROOT/'models/daily'/algo/'initial.zip',device='cpu',**({} if algo=='ppo' else {'buffer_size':1}))
        for year in (2023,2024,2025,2026):
            for scenario,slip in (('base',.0005),('stress',.001)):
                for variant,controller in (('trained',current),('initial_controller',initial)):
                    log,m=replay(p,ctx,prior,controller,year,slip,algo,deadline)
                    atomic_csv(log,args.out/f'{algo}_{variant}_{year}_{scenario}.csv')
                    rows.append(dict(algorithm=algo,variant=variant,year=year,scenario=scenario,**m))
        atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv');print(algo,'complete',flush=True)
    atomic_json(args.out/'completed.json',dict(cases=len(rows),server_contacted=False,promoted=False))


if __name__=='__main__':main()
