"""Re-evaluation of all 12-stock agents on the current tariff «Трейдер» (0.05% per stock trade, 390 RUB/month
shared by 10 accounts). The agents were trained with the tariff «Инвестор» (0.3%); here the frozen weights are
only replayed. Annual restarts with 100 000 RUB, years 2023-2026 (2026 to 20.10), slippage 5 bp (base) and
10 bp (stress); free cash in TMON for agents every 21 sessions and buy-and-hold, in TGLD for daily agents.

results/12stock_periodic21_walkforward.csv  agents every 21 sessions, each test year by its own fold model
                                             models/periodic21/<year> (trained on 2015..Y-4 ... see manifest),
                                             and the buy-and-hold of the same 12 stocks
results/12stock_periodic21_annual.csv       deployed fold-2026 models (every 21 sessions and the original daily
                                             controllers) and buy-and-hold: validation years 2023-2025, test 2026
results/12stock_daily_annual.csv            deployed daily agents: fold-2026 prior ensemble with the initial
                                             controller, with the mean of 4 trained controllers (on the server),
                                             and with the "first action, then hold" control

python -m stock12.tools.reevaluate_trader
"""
import time

import pandas as pd
import torch

from stock12.context import fold
from stock12.evaluate import replay
from stock12.fund_parking_probe import fund_panel
from stock12.panel import ROOT, load_panel
from stock12.policies import Prior, daily_controller
from stock12.replay_refinement import load_model
from stock12.tools.constrained_daily_activity_v2 import HoldAfterFirst, replay as replay_daily
from stock12.tools.constrained_daily_ensemble import MeanAction

YEARS = (2023, 2024, 2025, 2026)
SCENARIOS = (('base', .0005), ('stress', .001))
RESULTS = ROOT / 'results'


def walkforward(p):
    rows = []
    for year in YEARS:
        ctx = fold(p, year)
        for algo in ('ppo', 'sac', 'td3'):
            prior = Prior(algo, year)
            for scenario, slip in SCENARIOS:
                _, m = replay(p, year, ctx, prior, 'periodic21', None, slip, True)
                rows.append(dict(algorithm=algo, strategy='periodic21', fold=year, year=year, scenario=scenario, **m))
        for scenario, slip in SCENARIOS:
            _, m = replay(p, year, ctx, prior, 'buy_hold', None, slip, True)
            rows.append(dict(algorithm='baseline', strategy='buy_hold', fold=year, year=year, scenario=scenario, **m))
        print('walk-forward', year, flush=True)
    return pd.DataFrame(rows)


def deployed(p):
    ctx = fold(p, 2026)
    rows = []
    for algo in ('ppo', 'sac', 'td3'):
        prior, controller = Prior(algo, 2026), daily_controller(algo)
        for year in YEARS:
            for scenario, slip in SCENARIOS:
                for strategy in ('daily', 'periodic21', 'buy_hold'):
                    if strategy == 'buy_hold' and algo != 'ppo':
                        continue
                    _, m = replay(p, year, ctx, prior, strategy, controller if strategy == 'daily' else None, slip, True)
                    rows.append(dict(algorithm=algo if strategy != 'buy_hold' else 'baseline', strategy=strategy,
                                     year=year, scenario=scenario, **m))
        print('deployed', algo, flush=True)
    return pd.DataFrame(rows)


def daily(p):
    ctx = fold(p, 2026)
    trained = ROOT / 'models/daily_constrained_20261028'
    rows = []
    for algo in ('ppo', 'sac', 'td3'):
        prior, initial = Prior(algo, 2026), daily_controller(algo)
        ensemble = MeanAction([load_model(algo, trained / algo / f'seed{s}/trained.zip') for s in range(4)])
        for year in YEARS:
            for scenario, slip in SCENARIOS:
                for variant in ('initial', 'ensemble', 'same_ensemble_first_action_then_hold'):
                    policy = initial if variant == 'initial' else ensemble if variant == 'ensemble' else HoldAfterFirst(ensemble)
                    _, m = replay_daily(p, ctx, prior, policy, year, slip, algo, time.time() + 3600)
                    rows.append(dict(algorithm=algo, variant=variant, year=year, scenario=scenario, **m))
        print('daily', algo, flush=True)
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(1)
    p = load_panel()
    w = walkforward(p)
    w.to_csv(RESULTS / '12stock_periodic21_walkforward.csv', index=False)
    d = deployed(p)
    d.to_csv(RESULTS / '12stock_periodic21_annual.csv', index=False)
    x = daily(fund_panel(load_panel(), 'TGLD'))
    x.to_csv(RESULTS / '12stock_daily_annual.csv', index=False)
    pd.set_option('display.width', 200)
    cols = ['total_return', 'excess_sharpe', 'max_drawdown']
    print(w.groupby(['algorithm', 'scenario'])[cols].mean().round(4).to_string())
    print(d.groupby(['algorithm', 'strategy', 'scenario'])[cols].mean().round(4).to_string())
    print(x.groupby(['algorithm', 'variant', 'scenario'])[cols + ['hold_days']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
