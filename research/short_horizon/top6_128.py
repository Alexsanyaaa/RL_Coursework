"""Extend each 64-actor top-6 pool to 128. No live services or broker access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .top6_extend import (ALGOS, BASE, DATA, ROOT, Actor, Agent, Features, groups,
                          panel_until, replay, train_one)

FILES = ('0.npz', '1.npz', 'normalization.npz', 'training.json', 'steps.json', 'validation_curve.csv')
METRICS = ['total_return', 'excess_sharpe', 'max_drawdown']


def read_pair(read, algo, seed, smoke=False):
    info = json.loads(read('training.json'))
    steps, interval = (250, 125) if smoke else (16000, 1000)
    expected = dict(algo=algo, seed=seed, fold=2026, steps=steps,
                    train=['2015-01-01', '2022-12-31'], validation=[2023, 2024, 2025])
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Wrong training protocol: {algo}_{seed}')
    curve = pd.read_csv(BytesIO(read('validation_curve.csv')))
    keys = ['valid_sharpe', 'valid_return']
    if (sorted(curve.step.tolist()) != list(range(interval, steps+1, interval))
            or not np.isfinite(curve[keys]).all().all()
            or curve.sort_values(keys, ascending=False).step.head(2).tolist() != json.loads(read('steps.json'))):
        raise ValueError(f'Invalid checkpoint selection: {algo}_{seed}')
    with np.load(BASE/'normalization.npz') as norm, np.load(BytesIO(read('normalization.npz'))) as z:
        for k in norm.files:
            np.testing.assert_allclose(z[k], norm[k], atol=1e-7, rtol=1e-6)
    pair = [Actor(BytesIO(read(f'{rank}.npz'))) for rank in range(2)]
    for actor in pair:
        y = actor(np.linspace(-1, 1, 228))
        if actor.kind != algo or y.shape != (31,) or not np.isfinite(y).all():
            raise ValueError(f'Invalid actor: {algo}_{seed}')
    return pair


def load64(path):
    panel = panel_until(DATA, '2026-10-20')
    features = Features(panel, Agent(BASE, 'ppo').rules)
    pools, controls = {}, []
    with zipfile.ZipFile(path) as z:
        if json.loads(z.read('original_manifest.json')) != json.loads((BASE/'manifest.json').read_text()):
            raise ValueError('Different base manifest')
        scores = pd.read_csv(z.open('scores.csv'))
        for algo in ALGOS:
            agent = Agent(BASE, algo)
            for seed in range(16, 32):
                agent.actors.extend(read_pair(lambda f: z.read(f'{algo}_{seed}/{f}'), algo, seed))
            if len(agent.actors) != 64:
                raise ValueError('Expected exactly 64 actors')
            metrics = replay(agent, panel, features)
            ref = scores[(scores.algo == algo) & (scores['size'] == 64)]
            np.testing.assert_allclose([list(metrics[k] for k in METRICS)], ref[METRICS], atol=1e-8, rtol=0)
            controls.append(dict(algo=algo, size=64, **metrics))
            pools[algo] = agent.actors
    return panel, features, pools, controls


def evaluate(out, seeds, smoke, context):
    panel, features, pools, controls = context
    rows = []
    for algo in ALGOS:
        agent = Agent(BASE, algo)
        pool = pools[algo].copy()
        for seed in seeds:
            folder = out/f'{algo}_{seed}'
            pool.extend(read_pair(lambda f: (folder/f).read_bytes(), algo, seed, smoke))
        if len(pool) != (66 if smoke else 128):
            raise ValueError('Incomplete training run')
        plan = groups(len(pool))
        next(plan)  # legacy reproduction row, excluded from the balanced design
        for i, ids in enumerate(plan, 1):
            agent.actors = [pool[k] for k in ids]
            rows.append(dict(algo=algo, size=len(ids), actors=' '.join(map(str, ids)),
                             temperature=agent.temp, **replay(agent, panel, features)))
            if i % 128 == 0:
                print(algo, i, 'simulations', flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out/'scores.csv', index=False)
    summary = scores.groupby(['algo', 'size'])[METRICS].mean()
    summary['variants'] = scores.groupby(['algo', 'size']).size()
    summary.to_csv(out/'summary.csv')
    pd.DataFrame(controls).to_csv(out/'control64.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive64', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    source = args.archive64 or ROOT/'runs/top6_64.zip'
    if not args.archive64 and not source.is_file():
        source = Path.home()/'Downloads/top6_64.zip'
    if not source.is_file():
        parser.error('Specify --archive64 PATH/TO/top6_64.zip')
    out = ROOT/'runs'/('top6_128_smoke' if args.smoke else 'top6_128')
    archive = out.with_suffix('.zip')
    if source.resolve() == archive.resolve():
        parser.error('Source and destination must differ')
    context = load64(source)
    print('Verified 64 actors per algorithm and all reference metrics', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(32, 33 if args.smoke else 64)
    tasks = [(out, algo, seed, args.smoke) for seed in seeds for algo in ALGOS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, _ in enumerate(executor.map(train_one, tasks), 1):
            print(f'{i}/{len(tasks)}', flush=True)
    evaluate(out, seeds, args.smoke, context)
    tmp = archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for _, algo, seed, _ in tasks:
            for filename in FILES:
                file = out/f'{algo}_{seed}'/filename
                z.write(file, file.relative_to(out))
        for filename in ('scores.csv', 'summary.csv', 'control64.csv'):
            z.write(out/filename, filename)
        z.write(BASE/'manifest.json', 'original_manifest.json')
        z.writestr('experiment.json', json.dumps(dict(smoke=args.smoke, seeds=list(seeds),
                   source_sha256=sha256(source.read_bytes()).hexdigest(), fold=2026,
                   period=['2026-01-05','2026-10-20'], actors_per_algorithm=66 if args.smoke else 128)))
    tmp.replace(archive)
    print(archive)


if __name__ == '__main__':
    main()
