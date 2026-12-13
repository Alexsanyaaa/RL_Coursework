"""Predeclared local execution ablation. Frozen weights and engine are unchanged."""
import argparse
import json
import shutil
import time
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .actions import decide
from .base_account import Costs
from .checksum import sha256
from .context import fold
from .features import LiquidCashView, observation, trade_target
from .fund import FundAccount
from .io import atomic_csv, atomic_json
from .metrics import summarize
from .panel import ROOT, load_panel
from .policies import Prior, daily_controller


class ConstantController:
    """Untrained timing control over an already trained stock-selection ensemble."""
    def predict(self, obs, deterministic=True):
        return np.array([.5, .9], dtype=np.float32), None


def initial_policies(algorithm, prior):
    # Imported only for the initial ZIP controls, never for frozen NumPy replay.
    from stable_baselines3 import PPO, SAC, TD3
    cls = {'ppo': PPO, 'sac': SAC, 'td3': TD3}[algorithm]
    extra = {} if algorithm == 'ppo' else {'buffer_size': 1}
    folder = ROOT / 'models/periodic21/2026' / algorithm
    untrained = copy(prior)
    untrained.actors = [cls.load(folder / f'seed{s}_initial.zip', device='cpu', **extra)
                        for s in range(4)]
    controller = cls.load(ROOT / 'models/daily' / algorithm / 'initial.zip', device='cpu', **extra)
    return untrained, controller


def simple_proposal(p, i, kind):
    ids = np.flatnonzero(p.eligible[i, :12])
    if kind == 'momentum63' and len(ids):
        scores = p.total_index[i, ids] - p.total_index[max(0, i-63), ids]
        ids = ids[np.argsort(-scores, kind='stable')[:3]]
    w = np.zeros(len(p.tickers))
    if len(ids):
        w[ids] = 1 / len(ids)
    return w


def run_case(p, ctx, prior, controller, year, mode, multiplier, slip, deadline,
             baseline=None, preserve_initial_funding=False, account_class=FundAccount):
    start, end = p.period(year)
    if ctx['end'] > start:
        raise ValueError('Training overlaps evaluation')
    p.fx_features = ctx['fx']
    a = account_class(p, start, end, Costs(100000, .003, 0, slip), universal=False, parking=True)
    decisions = []
    funded = False
    while a.i < end:
        if time.time() >= deadline:
            raise TimeoutError('Bounded execution probe stopped')
        wanted = None
        info = dict(signal_date=str(p.dates[a.i]), intensity=np.nan, stock_share=np.nan,
                    requested_l1=0., learned_hold=False)
        if baseline:
            if baseline != 'fund_only' and ((baseline == 'buy_hold' and a.i == start) or (baseline != 'buy_hold' and (a.i-start) % 21 == 0)):
                proposal = simple_proposal(p, a.i, baseline)
                wanted = proposal if baseline == 'buy_hold' else trade_target(LiquidCashView(a), proposal)
        elif mode == 'daily':
            obs, proposal = prior.state(a, ctx['scale'])
            action, _ = controller.predict(obs, deterministic=True)
            wanted = decide(LiquidCashView(a), proposal, action)
            info.update(intensity=float(action[0]), stock_share=float((action[1]+1)/2),
                        learned_hold=bool(action[0] <= 0))
        elif (a.i-start) % 21 == 0:
            _, proposal = prior.state(a, ctx['scale'])
            wanted = trade_target(LiquidCashView(a), proposal)
        if wanted is not None:
            current = LiquidCashView(a).weights()
            info['requested_l1'] = float(np.abs(wanted-current).sum())
            # Decision/hold/calendar and the original 21-session deadband stay intact.
            # The multiplier changes only the size of an already requested stock move.
            effective = 1. if preserve_initial_funding and not funded else multiplier
            wanted = current + effective * (wanted-current)
        a.advance(wanted)
        funded = funded or bool(np.any(a.units[:-1] > 0))
        decisions.append(info)
    log = a.frame()
    for key in decisions[0]:
        log[key] = [np.nan] + [x[key] for x in decisions]
    log['regime'] = 'all'
    d = log.iloc[1:]
    if (d.cash < -1e-6).any() or (d.borrow > 0).any() or d.attribution_error.abs().max() > 1e-6:
        raise ValueError('Account reconciliation or no-borrow constraint failed')
    m = summarize(log)
    m.update(mean_stock_exposure=float(d.stock_opening_exposure.mean()),
             mean_fund_exposure=float(d.fund_opening_exposure.mean()),
             stock_orders=int(d.stock_orders.sum()), fund_orders=int(d.fund_orders.sum()),
             total_cost_rub=float(d[['commission', 'service', 'slippage', 'borrow']].sum().sum()),
             turnover_rub=float(d.slippage.sum()/slip),
             win_day_rate=float((d.log_return > 0).mean()),
             near_cash_days=int((d.stock_opening_exposure < .1).sum()),
             max_attribution_error=float(d.attribution_error.abs().max()),
             mean_action_intensity=float(d.intensity.mean()) if mode == 'daily' and not baseline else None,
             mean_action_stock_share=float(d.stock_share.mean()) if mode == 'daily' and not baseline else None,
             learned_hold_days=int(d.learned_hold.sum()) if mode == 'daily' and not baseline else None)
    return log, m


def choose(rows):
    """Uses validation rows only. Conditions are fixed before the first replay."""
    frame = pd.DataFrame(rows)
    frame = frame[frame.year.isin([2023, 2024, 2025])]
    selected = []
    for algo in ['ppo', 'sac', 'td3']:
        for mode in ['daily', 'periodic21']:
            sub = frame[(frame.algorithm == algo) & (frame.strategy == mode)]
            base = sub[sub.variant == 'current'].set_index(['year', 'scenario'])
            initial = sub[sub.variant == 'initial'].set_index(['year', 'scenario'])
            if len(base) != 6 or len(initial) != 6:
                raise ValueError('Selection needs all three validation years at both slippages')
            candidates = []
            for variant in ['damp075', 'damp050']:
                candidate = sub[sub.variant == variant].set_index(['year', 'scenario']).loc[base.index]
                delta = candidate.excess_sharpe - base.excess_sharpe
                delta_return = candidate.total_return - base.total_return
                eligible = bool(delta.mean() >= .03 and delta_return.mean() >= 0
                    and (delta.groupby(level='year').mean() > 0).sum() >= 2
                    and delta_return.groupby(level='scenario').mean().min() >= -.01
                    and delta_return.min() >= -.03
                    and candidate.max_drawdown.mean() <= base.max_drawdown.mean()+.03
                    and candidate.mean_stock_exposure.mean() >= base.mean_stock_exposure.mean()-.10)
                candidates.append(dict(variant=variant, eligible=eligible, delta_sharpe=float(delta.mean()),
                    delta_return=float(delta_return.mean()),
                    validation_sharpe=float(candidate.excess_sharpe.mean()),
                    validation_return=float(candidate.total_return.mean()),
                    beats_initial_both=bool(candidate.excess_sharpe.mean() > initial.excess_sharpe.mean()
                        and candidate.total_return.mean() > initial.total_return.mean())))
            accepted = sorted([c for c in candidates if c['eligible']],
                              key=lambda c: (c['validation_sharpe'], c['validation_return']), reverse=True)
            selected.append(dict(algorithm=algo, strategy=mode,
                selected=accepted[0]['variant'] if accepted else 'current', candidates=candidates,
                status='candidate_for_confirmation' if accepted else 'no_execution_improvement'))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=180)
    parser.add_argument('--preserve-initial-funding', action='store_true',
                        help='Apply the first stock purchase unchanged; damp later moves')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory, including after a partial run')
    deadline = time.time() + args.max_seconds
    atomic_json(args.out/'protocol.json', dict(
        hypothesis='Partial execution reduces turnover/costs without erasing stock-selection benefit',
        algorithms=['ppo', 'sac', 'td3'], strategies=['daily', 'periodic21'],
        multipliers={'current': 1., 'damp075': .75, 'damp050': .5},
        preserve_initial_funding=args.preserve_initial_funding,
        training='none; frozen2026 cohort, original gradient prefix2015-2022',
        validation=[2023, 2024, 2025], diagnostics=[2026], capital_per_year=100000,
        commission_stock=.003, commission_tmon=0, slippages=[.0005, .001],
        selection='Mean VAL excess Sharpe >= current+0.03; mean return >= current; '
            'Sharpe improves in>=2/3 years; scenario mean return delta>=-1pp; '
            'each return delta>=-3pp; mean MDD delta<=3pp; mean stock share delta>=-10pp. '
            'Rank eligible by Sharpe then return. Otherwise retain current. '
            'Initial controls reported separately; no automatic promotion.',
        controls=['current eight actors', 'four initial stock actors at same temperature',
                  'initial daily controller over trained prior', 'constant daily0.5/0.95 over trained prior',
                  'buy_hold', 'equal21 with20pp gate', 'momentum63 top3 every21 with20pp gate'],
        limitations='Known history, no independent test. Partial execution is a fixed wrapper, not new RL. '
            'Daily feedback changes; liquidation unchanged. No cash/fund attribution claim from this ablation.',
        data_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
            [ROOT/'data/manifest.json', ROOT/'data/panel.npz', ROOT/'data/tmon/candles.csv']},
        code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (ROOT/'research').glob('*.py')},
        model_manifest_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (ROOT/'models').rglob('manifest.json')},
        live_modified=False, independent_future_evidence=False))
    for source in (ROOT/'research').glob('*.py'):
        target = args.out/'source/research'/source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    p = load_panel()
    ctx = fold(p, 2026)
    policies = {}
    for algo in ['ppo', 'sac', 'td3']:
        prior = Prior(algo)
        untrained, initial = initial_policies(algo, prior)
        policies[algo] = (prior, daily_controller(algo), untrained, initial)
    rows = []

    def record(algo, mode, variant, year, slip, prior, controller, multiplier=1., baseline=None):
        log, metrics = run_case(p, ctx, prior, controller, year, mode, multiplier, slip, deadline,
                                baseline, args.preserve_initial_funding)
        scenario = 'base' if slip == .0005 else 'stress'
        row = dict(algorithm=algo, strategy=mode, variant=variant, year=year, scenario=scenario,
                   role='validation' if year < 2026 else 'known_history_diagnostic', **metrics)
        rows.append(row)
        atomic_csv(log, args.out/f'{algo}_{mode}_{variant}_{year}_{scenario}.csv')
        atomic_csv(pd.DataFrame(rows), args.out/'comparison.csv')

    for years in ([2023, 2024, 2025], [2026]):
        if years == [2026]:
            # This decision exists on disk BEFORE any2026 variant is run.
            atomic_json(args.out/'selection.json', choose(rows))
        for algo, (prior, controller, untrained, initial) in policies.items():
            for mode in ['daily', 'periodic21']:
                for year in years:
                    for slip in [.0005, .001]:
                        for variant, multiplier in [('current', 1.), ('damp075', .75), ('damp050', .5)]:
                            record(algo, mode, variant, year, slip, prior, controller, multiplier)
                        record(algo, mode, 'initial', year, slip,
                               prior if mode == 'daily' else untrained, initial)
                        if mode == 'daily':
                            record(algo, mode, 'constant', year, slip, prior, ConstantController())
                print(algo, mode, years, 'done', flush=True)
        for year in years:
            for slip in [.0005, .001]:
                for baseline in ['buy_hold', 'equal21', 'momentum63']:
                    record('baseline', baseline, baseline, year, slip, None, None, baseline=baseline)
    atomic_json(args.out/'completed.json', dict(cases=len(rows), live_modified=False,
        selection_sha256=sha256(args.out/'selection.json')))


if __name__ == '__main__':
    main()
