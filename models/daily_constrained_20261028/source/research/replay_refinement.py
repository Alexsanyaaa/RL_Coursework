"""Bounded matched refinement with fresh-replay warmup and full ensemble evaluation."""
import argparse
from copy import copy
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC, TD3

from .actions import decide
from .checkpoints import latest_checkpoint, restore_checkpoint, save_checkpoint
from .checksum import sha256
from .context import fold
from .dispatch import Job, run_jobs
from .envs import TradingEnv
from .execution_probe import run_case
from .features import LiquidCashView, decode, trade_target
from .io import atomic_csv, atomic_json, atomic_model
from .lock import file_lock
from .panel import ROOT, load_panel
from .policies import Prior, daily_controller
from .train import actor_state, learn_to

CLASSES = {'ppo': PPO, 'sac': SAC, 'td3': TD3}


def fresh_replay_warmup(model, transitions=256):
    """learning_starts is absolute in SB3, including after load/reset=False."""
    if isinstance(model, PPO):
        return None
    if model.replay_buffer.size() != 0:
        raise ValueError('Warmup adjustment applies only to a new empty replay')
    if transitions < model.batch_size:
        raise ValueError('Collect at least one full batch before updates')
    model.learning_starts = int(model.num_timesteps)+transitions
    return model.learning_starts


class AlignedEnv(TradingEnv):
    """Same ledger/reward; match the previously selected TD3 daily execution rule."""
    def __init__(self, mode, algorithm, multiplier):
        prior = Prior(algorithm)
        super().__init__(mode, algorithm, 2026, parking=True, temperature=prior.temperature)
        self.multiplier = multiplier

    def reset(self, **kwargs):
        self.funded = False
        return super().reset(**kwargs)

    def step(self, action):
        a = self.account
        if self.mode == 'daily':
            wanted = decide(LiquidCashView(a), self.proposal, action)
        else:
            wanted = trade_target(LiquidCashView(a), decode(self.p, a.i, action, self.temperature))
        if wanted is not None and self.funded:
            current = LiquidCashView(a).weights()
            wanted = current+self.multiplier*(wanted-current)
        reward = 0.
        for k in range(1 if self.mode == 'daily' else 21):
            row = a.advance(wanted if k == 0 else None)
            self.funded = self.funded or bool(np.any(a.units[:-1] > 0))
            reward += 100*(row['log_return']-self.reference[a.i])
            if a.i >= a.end:
                break
        return self._state(), float(reward), a.i >= a.end, False, {'equity': row['equity']}


class MeanController:
    def __init__(self, policies):
        self.policies = policies

    def predict(self, obs, deterministic=True):
        return np.mean([p.predict(obs, deterministic=True)[0] for p in self.policies], axis=0).astype(np.float32), None


def load_model(algorithm, path, **kwargs):
    return CLASSES[algorithm].load(path, device='cpu',
        **({} if algorithm == 'ppo' else {'buffer_size': 20000 if 'env' in kwargs else 1}), **kwargs)


def policy_pair(mode, algorithm, prior, model):
    if mode == 'daily':
        return prior, model
    single = copy(prior)
    single.actors = [model]
    return single, None


def val_rows(p, ctx, prior, controller, mode, multiplier, deadline):
    rows = []
    for year in [2023, 2024, 2025]:
        for scenario, slip in [('base', .0005), ('stress', .001)]:
            _, metrics = run_case(p, ctx, prior, controller, year, mode, multiplier, slip, deadline,
                                  preserve_initial_funding=True)
            rows.append(dict(year=year, scenario=scenario, **metrics))
    return rows


def train_worker(args):
    folder = args.out/args.mode/args.algorithm/f'seed{args.seed}'
    if (folder/'completed.json').is_file():
        return
    protocol = json.loads((args.out/'protocol.json').read_text(encoding='utf8'))
    for name, digest in protocol['code_sha256'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError('Code changed since protocol publication')
    multiplier = .5 if args.mode == 'daily' and args.algorithm == 'td3' else 1.
    env = AlignedEnv(args.mode, args.algorithm, multiplier)
    p, ctx, prior = env.p, env.ctx, env.prior
    checkpoint = latest_checkpoint(folder)
    if checkpoint:
        model, saved = restore_checkpoint(SimpleNamespace(cls=CLASSES[args.algorithm],off_policy=args.algorithm!='ppo'), checkpoint, folder)
        state = SimpleNamespace(history=saved['history'], best=saved['best'], best_step=saved['best_step'], _last=saved['last_eval'])
        start = json.loads((folder/'start.json').read_text(encoding='utf8'))
    else:
        if (folder/'start.json').exists():
            raise ValueError('Incomplete initial generation; use a new output')
        source = ROOT/'models/daily'/args.algorithm/'selected.zip' if args.mode == 'daily' else ROOT/'models/periodic21/2026'/args.algorithm/f'seed{args.seed}_rank0.zip'
        model = load_model(args.algorithm, source, env=env, seed=args.seed, force_reset=True)
        model.set_random_seed(args.seed)
        base = int(model.num_timesteps)
        boundary = fresh_replay_warmup(model)
        atomic_model(model, folder/'initial.zip')
        before_rows = val_rows(p, ctx, *policy_pair(args.mode,args.algorithm,prior,model), args.mode, multiplier, args.deadline)
        start = dict(base_timesteps=base, source=str(source.relative_to(ROOT)), source_sha256=sha256(source),
            initial_sha256=sha256(folder/'initial.zip'), replay_warmup_until=boundary,
            initial_update_count=int(model._n_updates), initial_validation=before_rows)
        atomic_json(folder/'start.json', start)
        state = SimpleNamespace(history=[],best=-float('inf'),best_step=0,_last=base)
        save_checkpoint(model,folder,state,0.)
    initial = load_model(args.algorithm,folder/'initial.zip')
    before = actor_state(initial,args.algorithm)
    target = start['base_timesteps']+args.steps
    while model.num_timesteps < target:
        learn_to(model,min(target,model.num_timesteps+512),args.deadline)
        rows = val_rows(p,ctx,*policy_pair(args.mode,args.algorithm,prior,model),args.mode,multiplier,args.deadline)
        score = float(np.mean([r['excess_sharpe'] for r in rows]))
        step = int(model.num_timesteps)
        atomic_model(model,folder/f'model_{step}.zip')
        changed = any(not torch.equal(v,before[k]) for k,v in actor_state(model,args.algorithm).items())
        state.history.append(dict(step=step,additional_decisions=step-start['base_timesteps'],score=score,
                                  metrics=rows,actor_changed=changed,update_count=int(model._n_updates)))
        if score > state.best:
            state.best,state.best_step = score,step
        state._last = step
        atomic_json(folder/'validation_history.json',state.history)
        save_checkpoint(model,folder,state,0.)
        print(args.mode,args.algorithm,args.seed,step-start['base_timesteps'],round(score,4),flush=True)
    atomic_json(folder/'completed.json',dict(best_trained_step=state.best_step,validation_score=state.best,
        additional_decisions=args.steps,actor_changed=changed,
        new_update_count=int(model._n_updates)-start['initial_update_count'],live_modified=False))


def launch(args):
    if any(p.name != '.run.lock' for p in args.out.iterdir()):
        raise ValueError('Use a new output directory; worker checkpoint resume remains separate')
    record = dict(modes=args.modes,algorithms=list(CLASSES),seeds=args.seeds,additional_decisions=args.steps,
        forecast=2026,training='2015-2022',validation=[2023,2024,2025],diagnostics=[2026],
        replay='Fresh replay, warmup256 NEW transitions, absolute learning_starts=loaded_steps+256',
        daily='Frozen stock priors; refine daily controllers; TD3 half execution as preceding local candidate',
        periodic21='Refine rank0 of every included seed; retain rank1. Full4-seed experiment required before promotion.',
        temperatures={a:Prior(a).temperature for a in CLASSES},
        reward='Unchanged100*(net log return - equal-stock market reference); no additional drawdown penalty',
        selection='Per-seed trained checkpoint with highest mean VAL excess Sharpe. '
            'Mean actions of all daily seeds; periodic rank0 replacements plus original rank1. '
            'Continue only if assembled VAL Sharpe improves>=0.03 and return does not fall; '
            'MDD mean no worse than3pp and>=3/4 seed changes improve both for confirmed extension. '
            'Otherwise preserve baseline. No2026 selection.',
        code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'research').glob('*.py')},
        packages={k:version(k) for k in ['torch','stable-baselines3','gymnasium','numpy','pandas']},
        data_sha256=sha256(ROOT/'data/panel.npz'),
        model_manifest_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'models').rglob('manifest.json')},
        live_modified=False,independent_future_evidence=False)
    atomic_json(args.out/'protocol.json',record)
    for source in (ROOT/'research').glob('*.py'):
        dest=args.out/'source/research'/source.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
    jobs=[]
    for mode in args.modes:
        for seed in args.seeds:
            for algorithm in CLASSES:
                folder=args.out/mode/algorithm/f'seed{seed}'
                command=(sys.executable,'-u','-m','research.replay_refinement','--worker','--out',str(args.out),
                    '--mode',mode,'--algorithm',algorithm,'--seed',str(seed),'--steps',str(args.steps),
                    '--deadline',str(args.deadline))
                jobs.append(Job(f'{mode} {algorithm} seed{seed}',command,folder,2026,algorithm,seed))
    run_jobs(jobs,args.workers,lambda j:print('[ok]',j.key,flush=True),args.out/'dispatcher_status.json',args.deadline)
    atomic_json(args.out/'training_completed.json',dict(jobs=len(jobs),live_modified=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--modes',nargs='+',choices=['daily','periodic21'],default=['daily','periodic21'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3])
    parser.add_argument('--steps',type=int,default=1024)
    parser.add_argument('--max-seconds',type=float,default=180)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--mode',choices=['daily','periodic21'])
    parser.add_argument('--algorithm',choices=list(CLASSES))
    parser.add_argument('--seed',type=int)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    args.out=args.out.resolve()
    if args.steps<512 or args.steps%512 or not set(args.seeds).issubset({0,1,2,3}) or args.workers<1:
        parser.error('Invalid bounded budget/seed set')
    torch.set_num_threads(1)
    if args.deadline is None:
        args.deadline=time.time()+args.max_seconds
    try:
        lock=args.out/(f'{args.mode}/{args.algorithm}/seed{args.seed}/.run.lock' if args.worker else '.run.lock')
        with file_lock(lock):
            train_worker(args) if args.worker else launch(args)
    except TimeoutError:
        print('Bounded stop; verified checkpoints and negative results retained',flush=True)
        return 124
    return 0


if __name__=='__main__':
    raise SystemExit(main())
