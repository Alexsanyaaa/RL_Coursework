"""Result tables of the main configuration «top-6 of 31»: the published numbers of the thesis, chapter 4.

python -m research.short_horizon.conc31_results walkforward  # results/top6_walkforward_annual.csv, results/top6_aging.csv
python -m research.short_horizon.conc31_results halves       # results/top6_seed_halves.csv
python -m research.short_horizon.conc31_results short        # results/top6_2k_annual.csv

Every test year Y has its own ensembles trained on 2015..Y-4: the 2 best validation checkpoints (years Y-3..Y-1)
of every seed, temperature chosen on the same validation years. Annual restarts with 100 000 RUB, tariff
«Трейдер», slippage 5 bp and 10 bp, 2026 to 20.10. Benchmark: equal weights of all available stocks of the 31,
same engine and costs. Win Rate: share of sessions with a positive return, of sessions beating the benchmark,
of calendar months with a positive return. Aging: each fold's ensemble kept frozen and the portfolio not
restarted from its test year to 20.10.2026 (protocol prompts/concentrated31_multiyear_20261106.json).
Needs the trained runs in runs/ (not in git): 16 seeds x 16 000 decisions; 2k runs: SAC 16 seeds, PPO and TD3 8.
"""
import sys

import numpy as np
import pandas as pd
import torch

from research.panel import ROOT
from research.production_expansion.env import bounds
from . import server31 as s
from .continuous_allocator import statistics

YEARS = (2023, 2024, 2025, 2026)
LAST = '2026-10-20'
SLIPS = (.0005, .001)
OUT = ROOT / 'results'
s.TOPK = 6
s.PREFIX = 'conc31'


def last(year):
    return LAST if year == 2026 else None


def rates(f, basket=None):
    r = np.expm1(f.log_return.iloc[1:].to_numpy())
    out = dict(win_days=float((r > 0).mean()))
    if basket is not None:
        b = np.expm1(basket.log_return.iloc[1:].to_numpy())
        out['win_vs_basket'] = float((r > b).mean())
    eq = f.set_index(pd.to_datetime(f.date)).equity
    monthly = eq.resample('ME').last()
    m = np.r_[monthly.iloc[0] / eq.iloc[0] - 1, monthly.pct_change().dropna().to_numpy()]
    out['win_months'] = float((m > 0).mean())
    return out


def span(data, policy, first, temp, slip, equal=False):
    """One account from `first` to 20.10.2026 without restarts (equal=True: equal weights of all available stocks)."""
    a, b = bounds(data.p, first, LAST)
    topk = s.TOPK
    if equal:
        s.TOPK = None
    try:
        env = s.Env31(data, a, b, slip, temp=temp, reward=False)
        obs, _ = env.reset()
        while env.account.i < b:
            obs, *_ = env.step(np.zeros(s.N) if equal else policy.predict(obs, deterministic=True)[0])
    finally:
        s.TOPK = topk
    return env.account.frame()


def calendar(f, policy, fold, slip, temp):
    eq = f.set_index(pd.to_datetime(f.date)).equity
    ends = eq.groupby(eq.index.year).last()
    starts = np.r_[eq.iloc[0], ends.to_numpy()[:-1]]
    row = dict(policy=policy, fold=fold, slippage=slip, temperature=temp, **statistics(f))
    row.update({f'return_{y}': float(e / b - 1) for y, e, b in zip(ends.index, ends.to_numpy(), starts)})
    return row


def walkforward():
    s.TAG, s.SEEDS = '16k', tuple(range(16))
    data = s.fold_data(2026)
    rows, aging, baskets = [], [], {}
    for year in YEARS:
        for slip in SLIPS:
            topk, s.TOPK = s.TOPK, None
            try:
                f = s.play(data, None, year, 4., slip, last(year), equal=True).account.frame()
            finally:
                s.TOPK = topk
            baskets[year, slip] = f
            rows.append(dict(policy='equal31', year=year, slippage=slip, temperature=np.nan, **statistics(f), **rates(f)))
    for slip in SLIPS:
        aging.append(calendar(span(data, None, '2023-01-01', 4., slip, equal=True), 'equal31', 2023, slip, np.nan))
    for algo in ('sac', 'ppo', 'td3'):
        for year in YEARS:
            d, pol, temp, _, _ = s.ensemble(algo, year)
            for slip in SLIPS:
                f = s.play(d, pol, year, temp, slip, last(year)).account.frame()
                rows.append(dict(policy=algo, year=year, slippage=slip, temperature=temp, **statistics(f),
                                 **rates(f, baskets[year, slip])))
                aging.append(calendar(span(d, pol, f'{year}-01-01', temp, slip), algo, year, slip, temp))
            print(algo, year, 'temperature', temp, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'top6_walkforward_annual.csv', index=False)
    a = pd.DataFrame(aging)
    a.to_csv(OUT / 'top6_aging.csv', index=False)
    cols = ['total_return', 'excess_sharpe', 'max_drawdown', 'win_days', 'win_vs_basket', 'win_months']
    print(r.groupby(['policy', 'slippage'])[cols].mean().round(4).to_string())
    print(r[r.slippage == .0005].pivot(index='year', columns='policy', values='total_return').mul(100).round(1).to_string())
    print(a[(a.fold == 2023) & (a.slippage == .0005)][['policy', 'total_return', 'max_drawdown']].round(4).to_string(index=False))


def halves():
    s.TAG = '16k'
    rows = []
    for label, seeds in (('0-7', range(8)), ('8-15', range(8, 16))):
        s.SEEDS = tuple(seeds)
        for algo in ('sac', 'ppo', 'td3'):
            for year in YEARS:
                d, pol, temp, _, _ = s.ensemble(algo, year)
                for slip in SLIPS:
                    f = s.play(d, pol, year, temp, slip, last(year)).account.frame()
                    rows.append(dict(seeds=label, algo=algo, year=year, slippage=slip, temperature=temp, **statistics(f)))
                print(label, algo, year, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'top6_seed_halves.csv', index=False)
    print(r[r.slippage == .0005].groupby(['seeds', 'algo'])[['total_return', 'excess_sharpe']].mean().round(4).unstack().to_string())


def short():
    s.TAG = '2k'
    rows = []
    for algo, n in (('sac', 16), ('ppo', 8), ('td3', 8)):
        s.SEEDS = tuple(range(n))
        for year in YEARS:
            d, pol, temp, _, _ = s.ensemble(algo, year)
            for slip in SLIPS:
                f = s.play(d, pol, year, temp, slip, last(year)).account.frame()
                rows.append(dict(policy=algo, seeds=n, year=year, slippage=slip, temperature=temp, **statistics(f)))
            print('2k', algo, year, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'top6_2k_annual.csv', index=False)
    print(r.groupby(['policy', 'seeds', 'slippage'])[['total_return', 'excess_sharpe', 'max_drawdown']].mean().round(4).to_string())


if __name__ == '__main__':
    torch.set_num_threads(1)
    dict(walkforward=walkforward, halves=halves, short=short)[sys.argv[1]]()
