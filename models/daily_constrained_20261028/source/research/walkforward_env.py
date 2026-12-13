"""New causal cohorts; no import of frozen policies or reference source trees."""
from copy import deepcopy
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from .actions import decide, market_reference
from .base_account import Costs
from .checksum import sha256
from .context import Scale
from .features import observation, decode, trade_target, LiquidCashView
from .fund import FundAccount
from .metrics import summarize
from .panel import load_panel, Panel
from .policy_rates import apply_rates


def dataset(folder, rates, rate_features=True):
    if folder is None:
        p = load_panel()
    else:
        folder = Path(folder)
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
        if manifest.get('quality_status') != 'reviewed':
            raise ValueError('Extended data require reviewed dividends, identities, board transitions and corporate actions')
        for name,digest in manifest['files'].items():
            if Path(name).name != name or sha256(folder/name) != digest: raise ValueError('Changed dataset')
        if not {'panel.npz','dividends.json','quality_report.json'}.issubset(manifest['files']):
            raise ValueError('Incomplete dataset manifest')
        with np.load(folder/'panel.npz',allow_pickle=False) as arrays:
            p = Panel(**{k:arrays[k].copy() for k in arrays.files})
        p.tickers = tuple(p.tickers.tolist())
        p.dividends = {int(k):[(int(j),float(v),np.datetime64(d,'D')) for j,v,d in values]
            for k,values in json.loads((folder/'dividends.json').read_text(encoding='utf8')).items()}
        if p.tickers[-1] != 'TMON@' or len(p.tickers) != 13: raise ValueError('Expected 12 stocks and actual TMON slot')
        if (p.tradable[:, -1] & (p.dates < np.datetime64('2025-02-25'))).any():
            raise ValueError('Synthetic pre-inception TMON is forbidden')
    if len(p.dates) < 300 or np.any(np.diff(p.dates) <= np.timedelta64(0,'D')):
        raise ValueError('Panel dates must be unique and increasing')
    if not np.isfinite(p.opens).all() or not np.isfinite(p.closes).all() or (p.opens <= 0).any() or (p.closes <= 0).any():
        raise ValueError('Invalid panel prices')
    return apply_rates(p,rates,rate_features)


def cohort(p, forecast, train_start):
    validation = list(range(forecast-3,forecast))
    end = p.period(validation[0])[0]
    if np.datetime64(train_start) < p.dates[0]:
        raise ValueError(f'Requested training {train_start}, but panel begins {p.dates[0]}; missing years cannot be invented')
    candidates = np.flatnonzero((p.dates >= np.datetime64(train_start)) & (p.eligible[:,:12].sum(1) >= 3))
    if not len(candidates): raise ValueError('No eligible training dates')
    start = int(candidates[0])
    if start+252 > end: raise ValueError('Insufficient past for a complete 252-session training episode')
    market = p.market_features[start:end+1]
    scale = Scale(np.zeros((13,4)),np.ones((13,4)),market.mean(0),np.maximum(market.std(0),.01),end)
    fx = p.fx_raw[start:end+1]
    mean,std = fx.mean(0),np.maximum(fx.std(0),.01)
    p.fx_features = np.clip((p.fx_raw-mean)/std,-5,5)
    # Absent instruments need no future stock moments: equity inputs are causal ranks.
    return dict(start=start,end=end,validation=validation,scale=scale,
        normalization=dict(stock=scale.as_dict(),fx=dict(mean=mean.tolist(),std=std.tolist(),start=start,end=end)))


def state(account, ctx):
    return np.r_[observation(LiquidCashView(account),ctx['scale']),account.p.rate_kind[account.i]].astype(np.float32)


class MeanPolicy:
    def __init__(self, models):
        if not models: raise ValueError('Empty policy ensemble')
        self.models = models

    def predict(self, obs, deterministic=True):
        return np.mean([m.predict(obs,deterministic=True)[0] for m in self.models],axis=0).astype(np.float32), None


def action_target(account, ctx, mode, policy, prior, temperature):
    base = state(account,ctx)
    if mode == 'periodic21':
        action = policy.predict(base,deterministic=True)[0]
        return trade_target(LiquidCashView(account),decode(account.p,account.i,action,temperature))
    proposal = decode(account.p,account.i,prior.predict(base,deterministic=True)[0],temperature)
    obs = np.r_[base,proposal[:12]].astype(np.float32)
    return decide(LiquidCashView(account),proposal,policy.predict(obs,deterministic=True)[0])


def account(p, start, end, slip):
    return FundAccount(p,start,end,Costs(capital=100000,commission=.003,service=0,slippage=slip),universal=False,parking=True)


def replay(p, ctx, year, mode, policy, prior=None, temperature=3., slip=.0005, deadline=None):
    import time
    start,end = p.period(year)
    if ctx['end'] > start: raise ValueError('Training overlaps evaluation')
    a = account(p,start,end,slip)
    while a.i < end:
        if deadline is not None and time.time() >= deadline: raise TimeoutError('Bounded evaluation')
        wanted = None
        if mode == 'daily' or (a.i-start)%21 == 0:
            wanted = action_target(a,ctx,mode,policy,prior,temperature)
        a.advance(wanted)
    log = a.frame(); log['regime'] = 'all'
    if (log.cash < -1e-6).any() or (log.borrow > 1e-8).any() or log.attribution_error.fillna(0).abs().max() > 1e-6:
        raise ValueError('Daily ledger failed: leverage or unreconciled equity')
    metrics = summarize(log)
    metrics.update(profitable_day_fraction=float((log.log_return.iloc[1:] > 0).mean()),
                   mean_stock_exposure=float(log.stock_opening_exposure.iloc[1:].mean()),
                   rate_reference='refinancing_then_key_policy_proxy')
    return log, metrics


class CohortEnv(gym.Env):
    def __init__(self, p, ctx, mode, prior=None, temperature=3.):
        super().__init__()
        if mode == 'daily' and prior is None: raise ValueError('Daily controller needs its own past-trained stock ensemble')
        self.p,self.ctx,self.mode,self.prior,self.temperature = deepcopy(p),ctx,mode,prior,temperature
        valid = (self.p.dates >= p.dates[ctx['start']]) & (self.p.eligible[:,:12].sum(1) >= 3)
        self.starts = np.flatnonzero(valid & (np.arange(len(p.dates))+252 <= ctx['end']))
        if not len(self.starts): raise ValueError('No complete training episode')
        self.reference = market_reference(p)
        self.sessions_seen = 0; self.decisions_seen = 0; self.seen_indices = set()
        self.action_space = spaces.Box(-1,1,(2 if mode == 'daily' else 12,),np.float32)
        self.observation_space = spaces.Box(-10,10,(107 if mode == 'daily' else 95,),np.float32)

    def _state(self):
        base = state(self.account,self.ctx)
        if self.mode == 'periodic21': return base
        self.proposal = decode(self.p,self.account.i,self.prior.predict(base,deterministic=True)[0],self.temperature)
        return np.r_[base,self.proposal[:12]].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start = int(options['start']) if options and 'start' in options else int(self.np_random.choice(self.starts))
        if start not in self.starts: raise ValueError('Episode outside training prefix')
        self.account = account(self.p,start,start+252,float(self.np_random.choice([.0005,.001])))
        return self._state(),{}

    def step(self, action):
        a = self.account
        if self.mode == 'daily': wanted = decide(LiquidCashView(a),self.proposal,action)
        else: wanted = trade_target(LiquidCashView(a),decode(self.p,a.i,action,self.temperature))
        reward = 0.; sessions = 0
        for k in range(1 if self.mode == 'daily' else 21):
            row = a.advance(wanted if k == 0 else None)
            reward += 100*(row['log_return']-self.reference[a.i])
            sessions += 1; self.seen_indices.add(a.i)
            if a.i >= a.end: break
        self.sessions_seen += sessions; self.decisions_seen += 1
        return self._state(),float(reward),a.i >= a.end,False,dict(
            equity=row['equity'],sessions=sessions,training_decisions=self.decisions_seen,
            training_sessions=self.sessions_seen,unique_training_sessions=len(self.seen_indices))
