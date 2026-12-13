"""NumPy-only replay of all six locally selected configurations and shared controls."""
import argparse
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
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=180)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    protocol = json.loads((args.experiment/'protocol.json').read_text(encoding='utf8'))
    choices = json.loads((args.experiment/'selection.json').read_text(encoding='utf8'))
    for group in ['data_sha256', 'model_manifest_sha256']:
        for name, digest in protocol[group].items():
            if sha256(ROOT/name) != digest:
                raise ValueError('Selected experiment inputs changed')
    expected = {(algo, mode) for algo in ['ppo','sac','td3'] for mode in ['daily','periodic21']}
    if {(x['algorithm'], x['strategy']) for x in choices} != expected or len(choices) != 6:
        raise ValueError('Need exactly six matched configurations')
    atomic_json(args.out/'protocol.json', dict(selection=choices,
        selection_sha256=sha256(args.experiment/'selection.json'),
        preserve_initial_funding=protocol['preserve_initial_funding'],
        years=[2023,2024,2025,2026], validation=[2023,2024,2025],
        independent_future_evidence=False, live_modified=False))
    p = load_panel()
    ctx = fold(p, 2026)
    rows = []
    deadline = time.time()+args.max_seconds
    for choice in choices:
        algo, mode = choice['algorithm'], choice['strategy']
        prior, controller = Prior(algo), daily_controller(algo)
        multiplier = protocol['multipliers'][choice['selected']]
        for year in [2023,2024,2025,2026]:
            for scenario, slip in [('base',.0005),('stress',.001)]:
                log, metrics = run_case(p,ctx,prior,controller,year,mode,multiplier,slip,deadline,
                    preserve_initial_funding=protocol['preserve_initial_funding'])
                rows.append(dict(algorithm=algo,strategy=mode,variant=choice['selected'],year=year,
                                 scenario=scenario,**metrics))
                atomic_csv(log,args.out/f'{algo}_{mode}_{year}_{scenario}.csv')
        print(algo,mode,choice['selected'],'done',flush=True)
    for baseline in ['buy_hold','equal21','momentum63']:
        for year in [2023,2024,2025,2026]:
            for scenario, slip in [('base',.0005),('stress',.001)]:
                log,metrics = run_case(p,ctx,None,None,year,baseline,1.,slip,deadline,baseline=baseline)
                rows.append(dict(algorithm='baseline',strategy=baseline,variant=baseline,year=year,
                                 scenario=scenario,**metrics))
                atomic_csv(log,args.out/f'baseline_{baseline}_{year}_{scenario}.csv')
    atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
    atomic_json(args.out/'completed.json',dict(cases=len(rows),live_modified=False,promoted=False))


if __name__ == '__main__':
    main()
