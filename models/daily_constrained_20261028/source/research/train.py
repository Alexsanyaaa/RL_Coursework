"""Bounded LOCAL experiments for PPO/SAC/TD3. Never contacts or deploys to VPS."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO,SAC,TD3
from stable_baselines3.common.callbacks import BaseCallback
from .builders import build_daily,build_periodic21
from .checkpoints import latest_checkpoint,restore_checkpoint,save_checkpoint
from .checksum import sha256
from .context import fold
from .dispatch import Job,run_jobs
from .envs import TradingEnv
from .evaluate import replay
from .io import atomic_json,atomic_model,atomic_csv
from .lock import file_lock
from .panel import ROOT,load_panel
from .policies import Prior,manifest

ALGOS=['ppo','sac','td3']
CLASSES={'ppo':PPO,'sac':SAC,'td3':TD3}


class Bounded(BaseCallback):
    def __init__(self,deadline):super().__init__();self.deadline=deadline
    def _on_step(self):
        if time.time()>=self.deadline:raise TimeoutError('Bounded local experiment')
        return True


def learn_to(model,target,deadline):
    while model.num_timesteps<target:
        n=target-int(model.num_timesteps)
        if isinstance(model,PPO):
            if n<model.n_steps:
                model.n_steps=n
                model.rollout_buffer=model.rollout_buffer_class(n,model.observation_space,model.action_space,
                    device=model.device,gamma=model.gamma,gae_lambda=model.gae_lambda,n_envs=model.n_envs,
                    **model.rollout_buffer_kwargs)
            n=(n//model.n_steps)*model.n_steps
        model.learn(n,reset_num_timesteps=False,callback=Bounded(deadline))


def actor_state(model,algorithm):
    source=model.policy.state_dict() if algorithm=='ppo' else model.actor.state_dict()
    prefixes=('mlp_extractor.policy_net.','action_net.') if algorithm=='ppo' else ('latent_pi.','mu.') if algorithm=='sac' else ('mu.',)
    return {k:v.detach().cpu().clone() for k,v in source.items() if k.startswith(prefixes)}


def validation(model,p,ctx,prior,args):
    rows=[]
    for year in ctx['validation']:
        for scenario,slip in [('base',.0005),('stress',.001)]:
            _,m=replay(p,year,ctx,prior,args.mode,model,slip,args.cash_asset=='tmon',args.deadline,args.temperature)
            rows.append(dict(year=year,scenario=scenario,**m))
    return float(np.mean([m['excess_sharpe'] for m in rows])),rows


def worker(args):
    folder=args.out/args.mode/args.algorithm/f'seed{args.seed}'
    record=json.loads((args.out/'protocol.json').read_text(encoding='utf8'))
    for name,digest in record['code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Worker code differs from protocol')
    if (folder/'completed.json').exists():return
    p=load_panel();ctx=fold(p,args.forecast);prior=Prior(args.algorithm,args.forecast)
    env=TradingEnv(args.mode,args.algorithm,args.forecast,args.drawdown_penalty,args.cash_asset=='tmon',args.temperature)
    checkpoint=latest_checkpoint(folder)
    if checkpoint:
        model,saved=restore_checkpoint(SimpleNamespace(cls=CLASSES[args.algorithm],off_policy=args.algorithm!='ppo'),checkpoint,folder)
        state=SimpleNamespace(history=saved['history'],best=saved['best'],best_step=saved['best_step'],_last=saved['last_eval'])
        start=json.loads((folder/'start.json').read_text(encoding='utf8'))
    else:
        if (folder/'start.json').exists():raise RuntimeError('Start exists without verified generation; use a new output')
        if args.warm_start:
            if args.mode=='daily':source=ROOT/'models/daily'/args.algorithm/'selected.zip'
            else:
                definition=manifest(ROOT/'models/periodic21'/str(args.forecast)/args.algorithm)
                item=next(v for v in definition['actors'] if v['seed']==args.seed%4 and v['file'].endswith('rank0.npz'))
                source=ROOT/'models/periodic21'/str(args.forecast)/args.algorithm/item['sb3_file']
            extra={'buffer_size':20000} if args.algorithm!='ppo' else {}
            model=CLASSES[args.algorithm].load(source,env=env,device='cpu',seed=args.seed,force_reset=True,**extra)
            model.set_random_seed(args.seed)
        else:model=build_daily(args.algorithm,env,args.seed) if args.mode=='daily' else build_periodic21(args.algorithm,env,args.seed,2048)
        base=int(model.num_timesteps)
        atomic_model(model,folder/'initial.zip')
        score,rows=validation(model,p,ctx,prior,args)
        start=dict(base_timesteps=base,initial_sha256=sha256(folder/'initial.zip'),initial_validation=score,
            source_kind='warm_start_fresh_replay' if args.warm_start else 'from_scratch',validation=rows)
        atomic_json(folder/'start.json',start)
        state=SimpleNamespace(history=[],best=-float('inf'),best_step=0,_last=base)
        save_checkpoint(model,folder,state,0.)
    if sha256(folder/'initial.zip')!=start['initial_sha256']:raise ValueError('Initial comparison changed')
    initial=CLASSES[args.algorithm].load(folder/'initial.zip',device='cpu',**({'buffer_size':1} if args.algorithm!='ppo' else {}))
    before=actor_state(initial,args.algorithm);target=start['base_timesteps']+args.steps
    while model.num_timesteps<target:
        next_step=min(target,model.num_timesteps+512)
        learn_to(model,next_step,args.deadline)
        changed=any(not torch.equal(v,before[k]) for k,v in actor_state(model,args.algorithm).items())
        if not changed or model._n_updates<=0:raise RuntimeError('Deterministic actor did not learn')
        score,rows=validation(model,p,ctx,prior,args)
        step=int(model.num_timesteps);atomic_model(model,folder/f'model_{step}.zip')
        state.history.append(dict(step=step,additional_decisions=step-start['base_timesteps'],score=score,metrics=rows))
        state._last=step
        if score>state.best:state.best=score;state.best_step=step
        atomic_json(folder/'validation_history.json',state.history);save_checkpoint(model,folder,state,0.)
        print(args.mode,args.algorithm,args.seed,'additional',step-start['base_timesteps'],'val',round(score,3),flush=True)
    atomic_json(folder/'completed.json',dict(additional_decisions=args.steps,best_trained_step=state.best_step,
        selected_sha256=sha256(folder/f'model_{state.best_step}.zip'),validation_score=state.best,
        initial_validation=start['initial_validation'],actor_changed=True,live_modified=False))


def main(args):
    definition=dict(mode=args.mode,algorithms=args.algorithms,seeds=args.seeds,forecast=args.forecast,
        additional_decisions=args.steps,warm_start=args.warm_start,drawdown_penalty=args.drawdown_penalty,
        temperature=args.temperature,cash_asset=args.cash_asset,
        code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'research').glob('*.py')},
        data_manifest_sha256=sha256(ROOT/'data/manifest.json'),
        model_manifest_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'models').rglob('manifest.json')},
        packages={k:version(k) for k in ['torch','stable-baselines3','gymnasium','numpy','pandas']},
        training=f'2015 through {args.forecast-4}',validation=list(range(args.forecast-3,args.forecast)),
        selection='Mean validation annual excess Sharpe at both slippages; trained checkpoints only; initial separately',
        reward='100*(net daily log return - equal-stock market log return - penalty*positive drawdown increase)',
        note='Portable NEW experiment, not an exact restart of archived training. Warm-start of one selected stock actor or daily controller; fresh replay. New21 training uses Investor tariff and explicit temperature. Aggregate updated stock actors as a separate validated ensemble before comparing with eight-actor baseline.',
        live_modified=False)
    marker=args.out/'protocol.json'
    if marker.exists() and json.loads(marker.read_text(encoding='utf8'))!=definition:raise ValueError('Protocol changed; use new output')
    atomic_json(marker,definition);jobs=[]
    for algorithm in args.algorithms:
        for seed in args.seeds:
            folder=args.out/args.mode/algorithm/f'seed{seed}'
            if (folder/'completed.json').exists():continue
            cmd=[sys.executable,'-u','-m','research.train','--out',str(args.out),'--mode',args.mode,'--forecast',str(args.forecast),
                '--steps',str(args.steps),'--algorithms',*args.algorithms,'--seeds',*map(str,args.seeds),'--algorithm',algorithm,
                '--seed',str(seed),'--deadline',str(args.deadline),'--cash-asset',args.cash_asset,
                '--drawdown-penalty',str(args.drawdown_penalty),'--temperature',str(args.temperature),
                '--warm-start' if args.warm_start else '--no-warm-start']
            jobs.append(Job(f'{args.mode} {algorithm} seed{seed}',tuple(cmd),folder,args.forecast,algorithm,seed))
    run_jobs(jobs,args.workers,lambda job:print('[ok]',job.key,flush=True),args.out/'dispatcher_status.json',args.deadline)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['daily','periodic21'],required=True)
    parser.add_argument('--algorithms',nargs='+',choices=ALGOS,default=ALGOS)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0])
    parser.add_argument('--forecast',type=int,choices=[2023,2024,2025,2026],default=2026)
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--max-seconds',type=float,default=180)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cash-asset',choices=['cash','tmon'],default='tmon')
    parser.add_argument('--drawdown-penalty',type=float,default=0.)
    parser.add_argument('--temperature',type=float,default=3.)
    parser.add_argument('--warm-start',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--algorithm',choices=ALGOS);parser.add_argument('--seed',type=int);parser.add_argument('--deadline',type=float)
    args=parser.parse_args();args.out=args.out.resolve()
    if args.steps<512 or args.steps%64 or args.workers<1 or args.max_seconds<=0:parser.error('Invalid bounded budget')
    if len(set(args.algorithms))!=len(args.algorithms) or sorted(set(args.seeds))!=args.seeds or min(args.seeds)<0:parser.error('Duplicate algorithms or invalid seeds')
    if args.mode=='daily' and args.forecast!=2026:parser.error('Current daily priors/controllers are the2026 cohort')
    if not 0<=args.drawdown_penalty<=1 or args.temperature<=0:parser.error('Invalid penalty or temperature')
    if args.algorithm and (args.algorithm not in args.algorithms or args.seed not in args.seeds):parser.error('Worker outside protocol')
    if args.deadline is None:args.deadline=time.time()+args.max_seconds
    torch.set_num_threads(1)
    try:
        lock=(args.out/args.mode/str(args.algorithm)/f'seed{args.seed}' if args.algorithm else args.out)/'.run.lock'
        with file_lock(lock):worker(args) if args.algorithm else main(args)
    except TimeoutError:
        print('[bounded stop] Same command resumes verified new generations.',flush=True);return 124
    return 0


if __name__=='__main__':raise SystemExit(cli())
