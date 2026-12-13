"""Bounded leave-one-stock-seed-out confirmation of the preselected TD3 wrapper."""
import argparse
from copy import copy
import json
from pathlib import Path
import time

import pandas as pd

from .checksum import sha256
from .context import fold
from .execution_probe import run_case
from .io import atomic_csv, atomic_json
from .panel import ROOT, load_panel
from .policies import Prior, daily_controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=120)
    args = parser.parse_args()
    selection = json.loads((args.screen/'selection.json').read_text(encoding='utf8'))
    chosen = next(x for x in selection if x['algorithm'] == 'td3' and x['strategy'] == 'daily')
    protocol = json.loads((args.screen/'protocol.json').read_text(encoding='utf8'))
    if chosen['selected'] != 'damp050' or not protocol['preserve_initial_funding']:
        raise ValueError('This confirmation is only for the declared funded TD3 candidate')
    if args.out.exists():
        parser.error('Use a new output directory')
    atomic_json(args.out/'protocol.json', dict(
        algorithm='td3', strategy='daily', multiplier=.5, preserve_initial_funding=True,
        leave_out_stock_seeds=[0, 1, 2, 3], validation=[2023, 2024, 2025], diagnostics=[2026],
        criterion='At least3/4 perturbations improve mean VAL return and Sharpe; aggregate deltas positive',
        limitation='Same seed0 daily controller throughout. This is ensemble sensitivity, '
                   'not four independently trained daily controller seeds or independent test.',
        selection_sha256=sha256(args.screen/'selection.json'),
        code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'research').glob('*.py')},
        live_modified=False))
    deadline = time.time()+args.max_seconds
    p = load_panel()
    ctx = fold(p, 2026)
    original = Prior('td3')
    controller = daily_controller('td3')
    rows = []
    for seed in range(4):
        prior = copy(original)
        prior.actors = [actor for actor, item in zip(original.actors, original.definition['actors'])
                        if item['seed'] != seed]
        if len(prior.actors) != 6:
            raise ValueError('Expected six actors after removing one seed pair')
        for year in [2023, 2024, 2025, 2026]:
            for scenario, slip in [('base', .0005), ('stress', .001)]:
                for variant, multiplier in [('current', 1.), ('damp050', .5)]:
                    log, m = run_case(p, ctx, prior, controller, year, 'daily', multiplier, slip,
                                      deadline, preserve_initial_funding=True)
                    rows.append(dict(omitted_seed=seed, year=year, scenario=scenario, variant=variant, **m))
                    atomic_csv(log, args.out/f'omit{seed}_{variant}_{year}_{scenario}.csv')
                    atomic_csv(pd.DataFrame(rows), args.out/'comparison.csv')
        print('omitted stock seed', seed, 'done', flush=True)
    frame = pd.DataFrame(rows)
    val = frame[frame.year < 2026]
    keys = ['omitted_seed', 'year', 'scenario']
    paired = val[val.variant == 'damp050'].merge(val[val.variant == 'current'], on=keys,
                                               suffixes=('_candidate', '_current'), validate='one_to_one')
    for metric in ['total_return', 'excess_sharpe', 'total_cost_rub']:
        paired['delta_'+metric] = paired[metric+'_candidate']-paired[metric+'_current']
    means = paired.groupby('omitted_seed')[['delta_total_return', 'delta_excess_sharpe', 'delta_total_cost_rub']].mean()
    wins = int(((means.delta_total_return > 0) & (means.delta_excess_sharpe > 0)).sum())
    atomic_csv(means.reset_index(), args.out/'validation_sensitivity.csv')
    atomic_json(args.out/'completed.json', dict(cases=len(rows), perturbations_improving_both=wins,
        passes_declared_check=bool(wins >= 3 and means.delta_total_return.mean() > 0 and means.delta_excess_sharpe.mean() > 0),
        independently_trained_daily_seeds=1, live_modified=False, promoted=False))


if __name__ == '__main__':
    main()
