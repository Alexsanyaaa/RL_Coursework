"""Local from-scratch two-level PPO/SAC/TD3 cohorts with explicit bounded budgets."""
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
from stable_baselines3 import PPO, SAC, TD3

from .builders import build_daily, build_periodic21
from .checkpoints import latest_checkpoint, restore_checkpoint, save_checkpoint
from .checksum import sha256
from .dispatch import Job, run_jobs
from .imoex_benchmark import year_result
from .io import atomic_csv, atomic_json, atomic_model
from .lock import file_lock
from .panel import ROOT
from .train import actor_state, learn_to
from .walkforward_env import dataset, cohort, CohortEnv, MeanPolicy, replay

CLASSES = dict(ppo=PPO,sac=SAC,td3=TD3)


def load_model(algo, path):
    return CLASSES[algo].load(path,device='cpu',**({'buffer_size':1} if algo != 'ppo' else {}))


def directory(args, year, algo, mode, seed):
    return args.out/str(year)/algo/mode/f'seed{seed}'


def ensemble(args, year, algo, mode, initial=False):
    models = []
    for seed in args.seeds:
        folder = directory(args,year,algo,mode,seed)
        selected = json.loads((folder/'selected.json').read_text(encoding='utf8'))
        if initial:
            paths = [('initial.zip',selected['initial_sha256'])]
        else:
            paths = [(x['file'],x['sha256']) for x in selected['models']]
        for name,digest in paths:
            if Path(name).name != name or sha256(folder/name) != digest: raise ValueError('Changed selected model')
            models.append(load_model(algo,folder/name))
    return MeanPolicy(models)


def validation(args, p, ctx, mode, model, prior):
    rows = []
    for year in ctx['validation']:
        for scenario,slip in [('base',.0005),('stress',.001)]:
            _,m = replay(p,ctx,year,mode,model,prior,args.temperature,slip,args.deadline)
            rows.append(dict(year=year,scenario=scenario,**m))
    score = float(np.mean([r['excess_sharpe'] for r in rows]))
    if not np.isfinite(score): raise ValueError('Nonfinite validation score')
    return score, rows


def worker(args):
    protocol = json.loads((args.out/'protocol.json').read_text(encoding='utf8'))
    for name,digest in protocol['code_sha256'].items():
        if sha256(ROOT/name) != digest: raise ValueError('Code differs from frozen protocol')
    year,algo,mode,seed = args.job_year,args.job_algo,args.job_mode,args.job_seed
    folder = directory(args,year,algo,mode,seed); folder.mkdir(parents=True,exist_ok=True)
    if (folder/'selected.json').exists(): return
    p = dataset(args.dataset,args.rates,args.rate_features == 'on')
    ctx = cohort(p,year,args.train_start)
    prior = ensemble(args,year,algo,'periodic21') if mode == 'daily' else None
    env = CohortEnv(p,ctx,mode,prior,args.temperature)
    total = args.daily_steps if mode == 'daily' else args.stock_steps
    interval = min(total,args.daily_checkpoint if mode == 'daily' else args.stock_checkpoint)
    checkpoint = latest_checkpoint(folder)
    if checkpoint:
        model,saved = restore_checkpoint(SimpleNamespace(cls=CLASSES[algo],off_policy=algo != 'ppo'),checkpoint,folder)
        history = saved['history']
        initial = json.loads((folder/'initial_metrics.json').read_text(encoding='utf8'))
        env = model.get_env().envs[0].unwrapped
    else:
        if (folder/'initial.zip').exists(): raise ValueError('Incomplete initialization: use a new output directory')
        model = build_daily(algo,env,seed) if mode == 'daily' else build_periodic21(algo,env,seed,total)
        if algo != 'ppo':
            model.learning_starts = max(256,model.batch_size,model.learning_starts)
            if model.learning_starts >= total: raise ValueError('Budget must exceed fresh-replay warmup')
        atomic_model(model,folder/'initial.zip')
        score,rows = validation(args,p,ctx,mode,model,prior)
        initial = dict(score=score,metrics=rows,sha256=sha256(folder/'initial.zip'))
        atomic_json(folder/'initial_metrics.json',initial)
        history = []
        save_checkpoint(model,folder,SimpleNamespace(history=history,best=-float('inf'),best_step=0,_last=0),0.)
    before = actor_state(load_model(algo,folder/'initial.zip'),algo)
    while model.num_timesteps < total:
        learn_to(model,min(total,int(model.num_timesteps)+interval),args.deadline)
        changed = any(not torch.equal(v,before[k]) for k,v in actor_state(model,algo).items())
        step = int(model.num_timesteps)
        atomic_model(model,folder/f'model_{step}.zip')
        score,rows = validation(args,p,ctx,mode,model,prior)
        history.append(dict(step=step,score=score,metrics=rows,actor_changed=changed,
            eligible_for_selection=bool(changed and model._n_updates > 0),
            sessions_seen=env.sessions_seen,unique_sessions_seen=len(env.seen_indices),
            sb3_update_counter=int(model._n_updates)))
        atomic_json(folder/'history.json',history)
        save_checkpoint(model,folder,SimpleNamespace(history=history,best=score,best_step=step,_last=step),0.)
        print(year,algo,mode,seed,'decisions',step,'sessions',env.sessions_seen,
              'updates',model._n_updates,'VAL',round(score,4),flush=True)
    ranked = sorted((r for r in history if r['eligible_for_selection']),key=lambda x:(-x['score'],x['step']))
    if not ranked: raise ValueError('No trained actor checkpoint; no learning claim allowed')
    selected = ranked[:2 if mode == 'periodic21' else 1]
    atomic_json(folder/'selected.json',dict(initial_sha256=initial['sha256'],initial_validation_score=initial['score'],
        models=[dict(file=f'model_{r["step"]}.zip',sha256=sha256(folder/f'model_{r["step"]}.zip'),
                     step=r['step'],score=r['score']) for r in selected],
        best_validation_improvement=ranked[0]['score']-initial['score'],
        selected_even_if_worse_than_initial=True,decisions=int(model.num_timesteps),
        sessions_seen=env.sessions_seen,unique_sessions_seen=len(env.seen_indices),
        sb3_update_counter=int(model._n_updates),source='from_scratch_own_past_cohort',server_contacted=False))


def collect(args, year):
    p = dataset(args.dataset,args.rates,args.rate_features == 'on'); ctx = cohort(p,year,args.train_start)
    index = pd.read_csv(args.index_history)
    rows = []
    for algo in args.algorithms:
        initial_prior = ensemble(args,year,algo,'periodic21',True)
        prior = ensemble(args,year,algo,'periodic21')
        for mode in args.modes:
            if mode == 'periodic21':
                variants = [('initial_weights',initial_prior,None),('trained',prior,None)]
            else:
                initial_controller = ensemble(args,year,algo,'daily',True)
                controller = ensemble(args,year,algo,'daily')
                variants = [('initial_weights',initial_controller,initial_prior),
                            ('trained_stocks_initial_controller',initial_controller,prior),
                            ('trained',controller,prior)]
            for variant,policy,stock_prior in variants:
                for scenario,slip in [('base',.0005),('stress',.001)]:
                    log,m = replay(p,ctx,year,mode,policy,stock_prior,args.temperature,slip,args.deadline)
                    rows.append(dict(year=year,algorithm=algo,mode=mode,variant=variant,scenario=scenario,**m))
                    atomic_csv(log,args.out/str(year)/'ledgers'/f'{algo}_{mode}_{variant}_{scenario}.csv')
    log,m = year_result(p,year,index)
    rows.append(dict(algorithm='IMOEX',mode='index',variant='fixed_reference',scenario='fixed_reference',**m))
    atomic_csv(log,args.out/str(year)/'ledgers'/'IMOEX.csv')
    atomic_csv(pd.DataFrame(rows),args.out/str(year)/'comparison.csv')
    return rows


def preflight(args):
    p = dataset(args.dataset,args.rates,args.rate_features == 'on')
    index = pd.read_csv(args.index_history)
    folds = []
    for year in args.years:
        ctx = cohort(p,year,args.train_start)
        # Verify benchmark and every validation year before any model is trained.
        for evaluation_year in ctx['validation']+[year]: year_result(p,evaluation_year,index)
        folds.append(dict(year=year,train_first=str(p.dates[ctx['start']]),train_last=str(p.dates[ctx['end']]),
            validation=ctx['validation'],evaluation=year,normalization=ctx['normalization']))
    return dict(panel_first=str(p.dates[0]),panel_last=str(p.dates[-1]),folds=folds,
                stock_inputs=95,daily_inputs=107,server_contacted=False)


def main(args):
    checked = preflight(args)
    if args.preflight:
        compact = dict(checked,folds=[{k:v for k,v in f.items() if k != 'normalization'} for f in checked['folds']])
        print(json.dumps(compact,ensure_ascii=True,indent=2)); return
    definition = dict(years=args.years,algorithms=args.algorithms,seeds=args.seeds,modes=args.modes,
        train_start=args.train_start,stock_steps=args.stock_steps,daily_steps=args.daily_steps,
        stock_checkpoint=args.stock_checkpoint,daily_checkpoint=args.daily_checkpoint,
        temperature=args.temperature,rate_features=args.rate_features,
        dataset_path=str(args.dataset) if args.dataset else None,
        rates_manifest_sha256=sha256(args.rates/'manifest.json'),
        data_manifest_sha256=sha256((args.dataset or ROOT/'data')/'manifest.json'),
        index_sha256=sha256(args.index_history),preflight=checked,
        code_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in (ROOT/'research').glob('*.py')},
        packages={k:version(k) for k in ('torch','stable-baselines3','gymnasium','numpy','pandas')},
        reward='100*(net log account return - equal available stock log return); no KS or Sharpe in reward',
        selection='Mean annual validation excess Sharpe, three prior years, base and stress; never evaluation year',
        steps='Agent decisions; daily1 session, periodic up to21; repeated sessions logged separately',
        budgets='Per seed and per forecast cohort; daily additionally needs stock training',
        costs=dict(capital=100000,stock_commission=.003,slippages=[.0005,.001],service=0),
        notes=['Historical retrospective, not new independent tests','No frozen pretrained priors',
               '95/107 inputs: one source-kind flag added','Same execution and temperature across algorithms',
               'Fixed surviving basket; no historical-universe reconstruction','Annual capital reset',
               'Initial comparisons and all negative checkpoints retained'],server_contacted=False)
    marker = args.out/'protocol.json'
    if marker.exists():
        if not args.resume: raise ValueError('Output exists: use --resume with identical protocol or choose a new output')
        if json.loads(marker.read_text(encoding='utf8')) != definition: raise ValueError('Changed protocol; choose a new output')
    else:
        if args.out.exists(): raise ValueError('Output directory already exists without protocol')
        atomic_json(marker,definition)
    common = ['--out',str(args.out),'--rates',str(args.rates),'--index-history',str(args.index_history),
              '--train-start',args.train_start,'--stock-steps',str(args.stock_steps),'--daily-steps',str(args.daily_steps),
              '--stock-checkpoint',str(args.stock_checkpoint),'--daily-checkpoint',str(args.daily_checkpoint),
              '--rate-features',args.rate_features,'--temperature',str(args.temperature),
              '--seeds',*map(str,args.seeds),'--algorithms',*args.algorithms,
              '--deadline',str(args.deadline)]
    if args.dataset: common += ['--dataset',str(args.dataset)]
    all_rows = []
    for year in args.years:
        atomic_json(args.out/str(year)/'normalization.json',next(f for f in checked['folds'] if f['year']==year))
        for mode in ['periodic21']+(['daily'] if 'daily' in args.modes else []):
            jobs = []
            for algo in args.algorithms:
                for seed in args.seeds:
                    folder = directory(args,year,algo,mode,seed)
                    if (folder/'selected.json').exists(): continue
                    cmd = [sys.executable,'-u','-m','research.walkforward_train',*common,
                           '--job-year',str(year),'--job-algo',algo,'--job-mode',mode,'--job-seed',str(seed)]
                    jobs.append(Job(f'{year} {algo} {mode} seed{seed}',tuple(cmd),folder,year,algo,seed))
            run_jobs(jobs,args.workers,lambda job:None,args.out/str(year)/f'dispatch_{mode}.json',args.deadline)
        all_rows.extend(collect(args,year))
        atomic_csv(pd.DataFrame(all_rows),args.out/'comparison.csv')
    frame = pd.DataFrame(all_rows)
    summary = frame.groupby(['algorithm','mode','variant','scenario'],dropna=False).agg(
        mean_annual_return=('total_return','mean'),mean_annual_sharpe=('excess_sharpe','mean'),
        mean_annual_max_drawdown=('max_drawdown','mean'),worst_annual_max_drawdown=('max_drawdown','max'),
        evaluated_years=('year','nunique')).reset_index()
    atomic_csv(summary,args.out/'summary.csv')
    atomic_json(args.out/'completed.json',dict(years=args.years,rows=len(frame),server_contacted=False))
    print('Completed. Return comparison.csv, summary.csv and protocol.json.',flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--rates',type=Path,default=ROOT/'data/policy_rates_20261027_v2')
    parser.add_argument('--index-history',type=Path,default=ROOT/'data/imoex_snapshot_20261026/IMOEX.csv')
    parser.add_argument('--dataset',type=Path,help='Reviewed independent expanded panel folder; default is original frozen panel')
    parser.add_argument('--train-start',default='2015-01-01')
    parser.add_argument('--years',nargs='+',type=int,default=[2026])
    parser.add_argument('--algorithms',nargs='+',choices=list(CLASSES),default=list(CLASSES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3])
    parser.add_argument('--modes',nargs='+',choices=['periodic21','daily'],default=['periodic21','daily'])
    parser.add_argument('--stock-steps',type=int,default=16384)
    parser.add_argument('--daily-steps',type=int,default=65536)
    parser.add_argument('--stock-checkpoint',type=int,default=2048)
    parser.add_argument('--daily-checkpoint',type=int,default=8192)
    parser.add_argument('--rate-features',choices=['on','off'],default='on')
    parser.add_argument('--temperature',type=float,default=3.)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--max-seconds',type=float,default=28800)
    parser.add_argument('--preflight',action='store_true'); parser.add_argument('--resume',action='store_true')
    parser.add_argument('--job-year',type=int); parser.add_argument('--job-algo',choices=list(CLASSES))
    parser.add_argument('--job-mode',choices=['periodic21','daily']); parser.add_argument('--job-seed',type=int)
    parser.add_argument('--deadline',type=float)
    args = parser.parse_args()
    for name in ('out','rates','index_history','dataset'):
        if getattr(args,name) is not None: setattr(args,name,getattr(args,name).resolve())
    if not 512 <= args.stock_steps <= 16384 or not 512 <= args.daily_steps <= 65536:
        parser.error('Maximum per-seed budgets: periodic21=16384, daily=65536; minimum512')
    if any(x%256 for x in (args.stock_steps,args.daily_steps,args.stock_checkpoint,args.daily_checkpoint)):
        parser.error('Budgets and checkpoint intervals must be positive multiples of256')
    if min(args.stock_checkpoint,args.daily_checkpoint,args.workers,args.max_seconds,args.temperature) <= 0:
        parser.error('Invalid positive parameter')
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or len(set(args.years)) != len(args.years):
        parser.error('Duplicate/invalid seeds or years')
    if len(set(args.algorithms)) != len(args.algorithms) or len(set(args.modes)) != len(args.modes):
        parser.error('Duplicate algorithms or modes')
    if args.deadline is None: args.deadline = time.time()+args.max_seconds
    torch.set_num_threads(1)
    try:
        if args.job_mode:
            if args.job_algo not in args.algorithms or args.job_seed not in args.seeds or args.job_year is None:
                parser.error('Worker outside protocol')
            with file_lock(directory(args,args.job_year,args.job_algo,args.job_mode,args.job_seed)/'.run.lock'): worker(args)
        elif args.preflight: main(args)
        else:
            # Parent lock outside output: preflight/new-output checks stay meaningful.
            with file_lock(args.out.parent/(args.out.name+'.lock')): main(args)
    except TimeoutError:
        print('Bounded stop: resume the same protocol with --resume. Only complete checkpoints are restored.',flush=True)
        return 124
    return 0


if __name__ == '__main__': raise SystemExit(cli())
