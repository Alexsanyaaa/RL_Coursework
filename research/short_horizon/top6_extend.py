"""Extend the 2026 top-6 ensembles offline. Run with --smoke first."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd

from research.panel import ROOT
from research.forward_conc31.decision import Agent, Features
from research.forward_weekly.export import actor_arrays
from research.forward_weekly.runtime import Actor
from research.production_expansion.env import bounds
from research.shared_expansion.run import panel_until
from research.trader_expansion.account import TraderAccount
from .continuous_allocator import statistics

BASE = ROOT / 'models/top6_20261106'
DATA = ROOT / 'data/expanded_history_lot_scenario_20261103'
ALGOS = ('ppo', 'sac', 'td3')


def selected(directory, count):
    curve = pd.read_csv(directory / 'validation_curve.csv')
    keys = ['valid_sharpe', 'valid_return']
    if len(curve) != count or not np.isfinite(curve[keys]).all().all():
        raise ValueError(f'Incomplete validation: {directory}')
    return curve.sort_values(keys, ascending=False).step.head(2).astype(int).tolist()


def train_one(task):
    from . import server31 as s
    out, algo, seed, smoke = task
    s.TOPK = 6
    name = f'{algo}_{seed}'
    final = out / name
    steps, interval = (250, 125) if smoke else (16000, 1000)
    if final.exists():
        info = json.loads((final / 'training.json').read_text())
        if (info['algo'], info['seed'], info['steps'], info['fold']) != (algo, seed, steps, 2026):
            raise ValueError(final)
        for i in range(2):
            Actor(final / f'{i}.npz')
        print('skip', name, flush=True)
        return
    print('training', name, flush=True)
    # Publish only complete seeds. Raw SB3 checkpoints live in scratch space.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp) / 'training'
        s.train(work, algo, seed, 2026, steps, interval)
        with np.load(BASE / 'normalization.npz') as old, np.load(work / 'normalization.npz') as new:
            for k in old.files:
                np.testing.assert_allclose(new[k], old[k], atol=1e-7, rtol=1e-6)
        keep = Path(tmp) / 'selected'
        keep.mkdir()
        top = selected(work, steps // interval)
        (keep / 'steps.json').write_text(json.dumps(top))
        for filename in ['training.json', 'validation_curve.csv', 'normalization.npz']:
            (work / filename).rename(keep / filename)
        for rank, step in enumerate(top):
            model = s.load(work / f'ckpt_{step}.zip', algo)
            path = keep / f'{rank}.npz'
            np.savez(path, kind=algo, **actor_arrays(model, algo))
            obs = np.linspace(-1, 1, 228, dtype=np.float32)
            expected = model.predict(obs, deterministic=True)[0]
            np.testing.assert_allclose(Actor(path)(obs), expected, atol=1e-5)
        keep.rename(final)


def groups(n):
    # Each network occurs equally often at a given size. Same IDs for all algorithms.
    rng = np.random.default_rng(20261212)
    yield tuple(range(32))  # reproduce the original 32 before testing the larger pool
    if n in (64, 128):
        sizes = (1, 4, 8, 16, 24, 32, 40, 48)
        if n == 128:
            sizes += (64, 80, 96, 112)
        for size in sizes:
            # Independent shuffled blocks. Within each block, shift by size
            # around a circle until every actor has equal coverage.
            stride = int(np.gcd(n, size))
            seen = set()
            while len(seen) < n:
                order = rng.permutation(n)
                block = {tuple(sorted(map(int, np.roll(order, i)[:size])))
                         for i in range(0, n, stride)}
                if seen.isdisjoint(block):
                    seen.update(block)
            yield from sorted(seen)
    yield tuple(range(n))


def replay(agent, panel, features):
    start, end = bounds(panel, '2026-01-01', '2026-10-20')
    account = TraderAccount(panel, start, end, .0005)
    while account.i < end:
        i = account.i
        state = dict(weights=account.weights(), nav=account.equity(panel.closes[i]),
                     peak=account.peak, holds_stocks=bool(account.units[:31].any()))
        decision = agent.decide(panel, features, i, state)
        for k in range(min(21, end-i)):
            account.advance(decision['target'] if k == 0 and decision['trade'] else None)
    return statistics(account.frame())


def evaluate(out, seeds):
    panel = panel_until(DATA, '2026-10-20')
    features = Features(panel, Agent(BASE, 'ppo').rules)
    reference = pd.read_csv(ROOT / 'results/top6_walkforward_annual.csv')
    rows = []
    for algo in ALGOS:
        agent = Agent(BASE, algo)
        pool = agent.actors + [Actor(out / f'{algo}_{seed}' / f'{rank}.npz')
                               for seed in seeds for rank in range(2)]
        for idx, ids in enumerate(groups(len(pool))):
            agent.actors = [pool[i] for i in ids]
            metrics = replay(agent, panel, features)
            if idx == 0:
                row = reference.query('policy == @algo and year == 2026 and slippage == 0.0005').iloc[0]
                for k, v in metrics.items():
                    np.testing.assert_allclose(v, row[k], atol=1e-8, rtol=0)
            rows.append(dict(algo=algo, size=len(ids), original=idx == 0,
                             actors=' '.join(map(str, ids)), temperature=agent.temp, **metrics))
        print('evaluated', algo, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'scores.csv', index=False)
    summary = df.groupby(['algo', 'size', 'original']).agg(
        variants=('actors','size'), total_return=('total_return','mean'),
        excess_sharpe=('excess_sharpe','mean'), max_drawdown=('max_drawdown','mean'))
    summary.to_csv(out / 'summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true', help='short pipeline check only')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    out = ROOT / 'runs' / ('top6_smoke' if args.smoke else 'top6_64')
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(16, 17 if args.smoke else 32)
    tasks = [(out, algo, seed, args.smoke) for seed in seeds for algo in ALGOS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, _ in enumerate(executor.map(train_one, tasks), 1):
            print(f'{i}/{len(tasks)}', flush=True)
    evaluate(out, seeds)
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive.with_suffix('.tmp'), 'w', zipfile.ZIP_DEFLATED) as z:
        for _, algo, seed, _ in tasks:
            for file in (out / f'{algo}_{seed}').iterdir():
                z.write(file, file.relative_to(out))
        for filename in ('scores.csv', 'summary.csv'):
            z.write(out / filename, filename)
        z.write(BASE / 'manifest.json', 'original_manifest.json')
    archive.with_suffix('.tmp').replace(archive)
    print(archive)


if __name__ == '__main__':
    main()
