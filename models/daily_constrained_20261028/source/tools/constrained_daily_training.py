"""Bounded PPO/SAC/TD3 warm-start pilot trained under the stock/cash constraints."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import torch

from research.actions import decide,market_reference
from research.base_account import Costs
from research.checksum import sha256
from research.context import fold
from research.dispatch import Job,run_jobs
from research.features import LiquidCashView
from research.fund_parking_probe import ParkingAccount,fund_panel
from research.io import atomic_csv,atomic_json,atomic_model
from research.panel import ROOT,load_panel
from research.policies import Prior
from research.replay_refinement import load_model,fresh_replay_warmup
from research.train import actor_state,learn_to
from tools.daily_stock_guard import guarded_target,is_bear
from tools.daily_cash_guard import cash_guard_target,lot_aware_proposal,protect_unavailable_fund,replay


class ConstrainedEnv(gym.Env):
    def __init__(self,algorithm):
        super().__init__();self.algorithm=algorithm
        self.p=fund_panel(load_panel(),'TGLD');self.ctx=fold(self.p,2026)
        self.prior=Prior(algorithm,2026);self.reference=market_reference(self.p)
        valid=(self.p.dates>=np.datetime64('2015-01-01'))&(self.p.eligible[:,:12].sum(1)>=3)
        self.starts=np.flatnonzero(valid & (np.arange(len(self.p.dates))+252<=self.ctx['end']))
        self.observation_space=spaces.Box(-10,10,(106,),np.float32)
        self.action_space=spaces.Box(-1,1,(2,),np.float32)
        self.sessions=0

    def state(self):
        obs,self.proposal=self.prior.state(self.account,self.ctx['scale']);return obs

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        start=int(options['start']) if options and 'start' in options else int(self.np_random.choice(self.starts))
        if start not in self.starts:raise ValueError('Episode outside TRAIN prefix')
        self.account=ParkingAccount(self.p,start,start+252,
            Costs(100000,.003,0,float(self.np_random.choice([.0005,.001]))),universal=False,parking=True)
        self.funded=False
        return self.state(),{}

    def step(self,action):
        a=self.account;p=self.p;view=LiquidCashView(a);current=view.weights()
        wanted=decide(view,self.proposal,action)
        if wanted is not None and self.algorithm=='td3' and self.funded:
            wanted=current+.5*(wanted-current)
        wanted,_,_=guarded_target(current,self.proposal,wanted,is_bear(self.reference,a.i))
        eq=a.equity(p.closes[a.i]);cash=a.cash/eq
        liquid=lot_aware_proposal(p,a.i,self.proposal,eq)
        if not p.tradable[a.i,-1]:
            fund=a.units[-1]*p.closes[a.i,-1]/eq
            wanted,_=protect_unavailable_fund(current,liquid,wanted,fund,a.receivable/eq)
        if cash>.05 and current[:-1].sum()<.2 and liquid.sum()>0:
            wanted,_=cash_guard_target(current,liquid,None,cash)
        else:wanted,_=cash_guard_target(current,liquid,wanted,cash)
        row=a.advance(wanted);self.sessions+=1
        self.funded=self.funded or bool(np.any(a.units[:-1]>0))
        reward=100*(row['log_return']-self.reference[a.i])
        return self.state(),float(reward),a.i>=a.end,False,{'equity':row['equity']}


def worker(args):
    folder=args.out/args.algorithm/f'seed{args.seed}';folder.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((args.out/'protocol.json').read_text(encoding='utf8'))
    for name,digest in protocol['code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Source lock changed')
    env=ConstrainedEnv(args.algorithm);source=ROOT/'models/daily'/args.algorithm/'selected.zip'
    model=load_model(args.algorithm,source,env=env,seed=args.seed,force_reset=True)
    model.set_random_seed(args.seed);base=int(model.num_timesteps);fresh_replay_warmup(model,256)
    before=actor_state(model,args.algorithm);atomic_model(model,folder/'initial.zip')
    rows=[]
    for year in (2023,2024,2025,2026):
        for scenario,slip in (('base',.0005),('stress',.001)):
            log,m=replay(env.p,env.ctx,env.prior,model,year,slip,args.algorithm,args.deadline)
            atomic_csv(log,folder/f'initial_{year}_{scenario}.csv')
            rows.append(dict(algorithm=args.algorithm,seed=args.seed,variant='initial',year=year,scenario=scenario,**m))
    learn_to(model,base+1024,args.deadline)
    changed=any(not torch.equal(v,before[k]) for k,v in actor_state(model,args.algorithm).items())
    if not changed:raise ValueError('Actor did not change')
    atomic_model(model,folder/'trained.zip')
    for year in (2023,2024,2025,2026):
        for scenario,slip in (('base',.0005),('stress',.001)):
            log,m=replay(env.p,env.ctx,env.prior,model,year,slip,args.algorithm,args.deadline)
            atomic_csv(log,folder/f'trained_{year}_{scenario}.csv')
            rows.append(dict(algorithm=args.algorithm,seed=args.seed,variant='trained',year=year,scenario=scenario,**m))
    atomic_csv(pd.DataFrame(rows),folder/'comparison.csv')
    atomic_json(folder/'completed.json',dict(additional_decisions=1024,sessions=env.sessions,actor_changed=True,
        training_last=str(env.p.dates[env.ctx['end']]),server_contacted=False))
    print(args.algorithm,args.seed,'completed',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=9);parser.add_argument('--max-seconds',type=int,default=480)
    parser.add_argument('--algorithm',choices=['ppo','sac','td3']);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--deadline',type=float);args=parser.parse_args();torch.set_num_threads(1)
    if args.algorithm:return worker(args)
    args.out.mkdir(parents=True,exist_ok=False);deadline=time.time()+args.max_seconds
    parent=ROOT/'runs/daily_cash_guard_20261028'
    prior=json.loads((parent/'protocol.json').read_text(encoding='utf8'))
    for name,digest in prior['code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Guard source changed')
    sources=[Path(__file__),ROOT/'tools/daily_cash_guard.py',ROOT/'tools/daily_stock_guard.py',*list((ROOT/'research').glob('*.py'))]
    atomic_json(args.out/'protocol.json',dict(
        algorithms=['ppo','sac','td3'],seeds=[0,1,2,3],workers=args.workers,additional_decisions=1024,
        training='Warm-start preserved trained daily controller, four stochastic seeds; rolling 252-session episodes only from 2015 to 2022, fresh off-policy replay with 256 transition warmup',
        gold='Actual TGLD only since 2021-08-25; before inception no fund trade and no simulated/backfilled returns',
        rules='90% stock target normal, 60% bearish, 5% cash cap, same actions/lots/costs as daily_cash_guard',
        reward='100*(net daily log account return - equal eligible stock basket log return)',
        evaluation=[2023,2024,2025,2026],selection_years=[2023,2024,2025],
        selection='Fixed before results; require at both slippages mean trained return>=initial+1pp, Sharpe>=initial+0.03, at least 3 of 4 seeds improve both, worst MDD<=initial+3pp, mean stock exposure>=60%, no daily cash>5% in any trained seed; 2026 never used for selection. No checkpoint search or auto-deploy.',
        limit='Known reused years, including 2026, not independent. 2026 ends October 20. Cash bound cannot be guaranteed when trading unavailable. One seed is not an ensemble. No futures in this run.',
        control='Same selected actor before further RL, same stock selector, constraints, data, costs, and dates; source checkpoints unchanged',
        code_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
        parent_protocol_sha256=sha256(parent/'protocol.json'),panel_sha256=sha256(ROOT/'data/panel.npz'),
        tgld_sha256=sha256(ROOT/'data/funds_snapshot_20261026/TGLD.csv'),
        model_sha256=prior['model_sha256'],server_contacted=False,promoted=False))
    for p in sources:
        target=args.out/'source'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    jobs=[]
    for algo in ('ppo','sac','td3'):
        for seed in range(4):
            folder=args.out/algo/f'seed{seed}'
            cmd=(sys.executable,'-u','-m','tools.constrained_daily_training','--out',str(args.out),
                '--algorithm',algo,'--seed',str(seed),'--deadline',str(deadline))
            jobs.append(Job(f'{algo} seed{seed}',cmd,folder,2026,algo,seed))
    run_jobs(jobs,args.workers,lambda j:None,args.out/'dispatcher.json',deadline)
    rows=[]
    for job in jobs:rows.extend(pd.read_csv(job.folder/'comparison.csv').to_dict('records'))
    atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
    atomic_json(args.out/'completed.json',dict(trainings=len(jobs),cases=len(rows),server_contacted=False,promoted=False))


if __name__=='__main__':main()
