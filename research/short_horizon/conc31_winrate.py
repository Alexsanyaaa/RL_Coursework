"""Win Rate of the 16k top-6 ensembles (16 seeds each) and equal weights, annual restarts 2023-2026, slippage 5 bp.

The published table (both slippages) is written by conc31_results walkforward; this script also keeps the daily
account frames used for figure 4.1 of the thesis.

Win Rate is reported three ways (thesis task: Sharpe, Drawdown, Win Rate):
- days: share of sessions with a positive daily return of the account;
- vs basket: share of sessions where the account beats the equal-weight 31-stock basket;
- months: share of calendar months with a positive return.
Also saves the daily account frames for the thesis figures.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from . import server31 as s
from .continuous_allocator import statistics

s.TOPK = 6; s.PREFIX = 'conc31'; s.TAG = '16k'; s.SEEDS = tuple(range(16))
OUT = Path('runs/conc31_winrate_20261114'); OUT.mkdir(parents=True, exist_ok=True)


def rates(f, basket=None):
    r = np.expm1(f.log_return.iloc[1:].to_numpy())
    out = dict(win_days=float((r > 0).mean()))
    if basket is not None:
        b = np.expm1(basket.log_return.iloc[1:].to_numpy()); out['win_vs_basket'] = float((r > b).mean())
    eq = f.set_index(pd.to_datetime(f.date)).equity
    monthly = eq.resample('ME').last().pct_change().dropna()
    first = eq.resample('ME').last().iloc[0] / eq.iloc[0] - 1
    m = np.r_[first, monthly.to_numpy()]
    out['win_months'] = float((m > 0).mean())
    return out


rows = []
data = s.fold_data(2026)
baskets = {}
for year in (2023, 2024, 2025, 2026):
    s.TOPK = None
    f = s.play(data, None, year, 4., .0005, '2026-10-20' if year == 2026 else None, equal=True).account.frame(); s.TOPK = 6
    baskets[year] = f; f.to_csv(OUT / f'equal31_{year}.csv', index=False)
    rows.append(dict(policy='equal31', year=year, **statistics(f), **rates(f)))
for algo in ('sac', 'ppo', 'td3'):
    for year in (2023, 2024, 2025, 2026):
        d, pol, temp, _, _ = s.ensemble(algo, year)
        f = s.play(d, pol, year, temp, .0005, '2026-10-20' if year == 2026 else None).account.frame()
        f.to_csv(OUT / f'{algo}_{year}.csv', index=False)
        rows.append(dict(policy=algo, year=year, **statistics(f), **rates(f, baskets[year])))
        print(algo, year, flush=True)
r = pd.DataFrame(rows); r.to_csv(OUT / 'annual.csv', index=False)
pd.set_option('display.width', 200)
print(r.groupby('policy')[['total_return', 'excess_sharpe', 'max_drawdown', 'win_days', 'win_vs_basket', 'win_months']].mean().round(3).to_string())
