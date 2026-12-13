"""Bounded local replay of daily policies with a causal stock-allocation guard."""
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
from research.execution_probe import ConstantController
from research.features import LiquidCashView
from research.fund_parking_probe import ParkingAccount, fund_panel
from research.imoex_benchmark import load_history, year_result
from research.io import atomic_csv, atomic_json
from research.metrics import summarize
from research.panel import ROOT, load_panel
from research.policies import Prior, daily_controller

NORMAL_FLOOR = .90
BEAR_FLOOR = .60
HOLD_TOLERANCE = .015


def is_bear(reference, i):
    """Both past 20 and 60 session basket returns are negative at signal close."""
    if i < 60:
        return False
    return bool(np.sum(reference[i-19:i+1]) < 0 and np.sum(reference[i-59:i+1]) < 0)


def guarded_target(current, proposal, desired, bearish):
    """Enforce the target floor even if the learned controller chooses hold.

    No synthetic fill: callers still execute at the next tradable open with lots.
    """
    current = np.asarray(current, float)
    proposal = np.asarray(proposal, float)
    floor = BEAR_FLOOR if bearish else NORMAL_FLOOR
    target = current.copy() if desired is None else np.asarray(desired, float).copy()
    if target.shape != proposal.shape or not np.isfinite(target).all():
        raise ValueError('Invalid target')
    target[-1] = 0.
    stock = float(target[:-1].sum())
    # A hold with small lot/price deviations does not trigger daily top-ups.
    if desired is None and stock >= floor - HOLD_TOLERANCE:
        return None, False, floor
    if stock < floor and proposal[:-1].sum() > 1e-12:
        target[:-1] += (floor-stock) * proposal[:-1] / proposal[:-1].sum()
        return target, True, floor
    return (None if desired is None else target), False, floor


def replay(p, ctx, prior, controller, year, slip, algorithm, guarded, deadline):
    start, end = p.period(year)
    if start < ctx['end']:
        raise ValueError('Training overlaps evaluation')
    a = ParkingAccount(p, start, end, Costs(100000, .003, 0, slip), universal=False, parking=True)
    reference = market_reference(p)
    rows = []
    funded = False
    while a.i < end:
        if time.time() > deadline:
            raise TimeoutError('Bounded local replay stopped')
        signal = str(p.dates[a.i])
        obs, proposal = prior.state(a, ctx['scale'])
        action, _ = controller.predict(obs, deterministic=True)
        current = LiquidCashView(a).weights()
        wanted = decide(LiquidCashView(a), proposal, action)
        # Match the existing daily TD3 refinement, preserving initial funding.
        if wanted is not None and algorithm == 'td3' and funded:
            wanted = current + .5 * (wanted-current)
        bearish = is_bear(reference, a.i)
        forced = False
        floor = BEAR_FLOOR if bearish else NORMAL_FLOOR
        if guarded:
            wanted, forced, floor = guarded_target(current, proposal, wanted, bearish)
        a.advance(wanted)
        funded = funded or bool(np.any(a.units[:-1] > 0))
        rows.append(dict(signal_date=signal, bearish=bearish, target_floor=floor if guarded else np.nan,
                         guard_intervened=forced, learned_hold=bool(action[0] <= 0)))
    log = a.frame()
    for key in rows[0]:
        log[key] = [np.nan] + [r[key] for r in rows]
    log['regime'] = 'all'
    d = log.iloc[1:]
    if d.cash.min() < -1e-6 or d.borrow.abs().max() > 1e-9 or d.attribution_error.abs().max() > 1e-6:
        raise ValueError('Invalid financial ledger')
    m = summarize(log)
    m.update(mean_stock_exposure=float(d.stock_opening_exposure.mean()),
             mean_fund_exposure=float(d.fund_opening_exposure.mean()),
             days_under_50_stock=int((d.stock_opening_exposure < .5).sum()),
             bear_days=int(d.bearish.sum()), guard_days=int(d.guard_intervened.sum()),
             learned_hold_days=int(d.learned_hold.sum()), stock_order_days=int((d.stock_orders > 0).sum()),
             stock_orders=int(d.stock_orders.sum()), fund_orders=int(d.fund_orders.sum()),
             max_attribution_error=float(d.attribution_error.abs().max()))
    return log, m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=240)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    deadline = time.time() + args.max_seconds
    sources = [Path(__file__), *list((ROOT/'research').glob('*.py'))]
    models = list((ROOT/'models/daily').rglob('*')) + list((ROOT/'models/periodic21/2026').rglob('*'))
    models = [x for x in models if x.is_file()]
    atomic_json(args.out/'protocol.json', dict(
        hypotheses='Daily stock traders with conditional fund residual and explicit exposure floor',
        formulas=dict(normal_floor=NORMAL_FLOOR, bear_floor=BEAR_FLOOR, hold_tolerance=HOLD_TOLERANCE,
                      bear='Equal eligible stock basket cumulative log return below zero over BOTH prior 20 and 60 sessions, inclusive of signal close',
                      allocation='If requested stock target is below floor, add the missing stock exposure along learned stock proposal; overrides hold if below floor minus tolerance'),
        algorithms=['ppo','sac','td3'], years_validation=[2023,2024,2025], diagnostic=[2026],
        scenarios={'base':.0005,'stress':.001}, capital=100000,
        variants=['current','guarded','guarded_initial_controller','guarded_constant_controller'],
        rl_attribution='Frozen daily actor versus own initial actor with same trained stock prior and same guard; constant timing/exposure controller also evaluated; guard is hand-coded, not RL',
        execution='Next available open, whole lots, 0.3% stock fees, zero fund commission within tariff limit, TGLD real candles, no shorts or borrowing; TD3 subsequent moves half-sized; 1000 reserve',
        limitations='Target floor is not a fill guarantee; prices, untradable instruments, fees, receivables and whole lots can reduce realized stocks. Market regime is causal proxy, not prediction of bear days. 2026 ends at 2026-10-20. Known validation, no independent test.',
        selection='No tuning against evaluation; no automatic promotion. Compare guard, activity, losses and drawdown for both scenarios; RL benefit against initial and constant controls.',
        code_sha256={x.relative_to(ROOT).as_posix():sha256(x) for x in sources},
        model_sha256={x.relative_to(ROOT).as_posix():sha256(x) for x in models},
        panel_sha256=sha256(ROOT/'data/panel.npz'), server_contacted=False, promoted=False))
    for p in sources:
        dest=args.out/'source'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p,dest)
    p=fund_panel(load_panel(),'TGLD')
    ctx=fold(p,2026)
    results=[]
    index=[]
    for year in (2023,2024,2025,2026):
        log, metrics=year_result(p,year,load_history())
        index.append(metrics)
        atomic_csv(log,args.out/f'IMOEX_{year}.csv')
    atomic_csv(pd.DataFrame(index),args.out/'imoex.csv')
    for algorithm in ('ppo','sac','td3'):
        prior=Prior(algorithm,2026)
        current=daily_controller(algorithm)
        cls={'ppo':PPO,'sac':SAC,'td3':TD3}[algorithm]
        options={} if algorithm=='ppo' else {'buffer_size':1}
        initial=cls.load(ROOT/'models/daily'/algorithm/'initial.zip',device='cpu',**options)
        variants=[('current',current,False),('guarded',current,True),
                  ('guarded_initial_controller',initial,True),('guarded_constant_controller',ConstantController(),True)]
        for year in (2023,2024,2025,2026):
            for scenario,slip in (('base',.0005),('stress',.001)):
                for variant,controller,guard in variants:
                    log,m=replay(p,ctx,prior,controller,year,slip,algorithm,guard,deadline)
                    atomic_csv(log,args.out/f'{algorithm}_{variant}_{year}_{scenario}.csv')
                    results.append(dict(algorithm=algorithm,variant=variant,year=year,scenario=scenario,**m))
        atomic_csv(pd.DataFrame(results),args.out/'comparison.csv')
        print(algorithm,'complete',flush=True)
    atomic_json(args.out/'completed.json',dict(cases=len(results),server_contacted=False,promoted=False))


if __name__ == '__main__':
    main()
