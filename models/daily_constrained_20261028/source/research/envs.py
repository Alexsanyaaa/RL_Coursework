import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .panel import load_panel
from .context import fold
from .features import observation,decode,trade_target,LiquidCashView
from .policies import Prior
from .actions import decide,market_reference
from .fund import FundAccount
from .base_account import Costs


class TradingEnv(gym.Env):
    """New experiments on the frozen prefix; one daily or one21-session decision."""
    def __init__(self,mode,algorithm,forecast,penalty=0.,parking=True,temperature=3.):
        super().__init__();self.mode,self.algorithm,self.forecast=mode,algorithm,forecast
        self.penalty,self.parking,self.temperature=penalty,parking,temperature
        self.p=load_panel();self.ctx=fold(self.p,forecast);self.p.fx_features=self.ctx['fx']
        self.prior=Prior(algorithm,forecast);self.reference=market_reference(self.p)
        valid=(self.p.dates>=np.datetime64('2015-01-01'))&(self.p.eligible[:,:12].sum(1)>=3)
        self.starts=np.flatnonzero(valid&(np.arange(len(self.p.dates))+252<=self.ctx['end']))
        if not len(self.starts):raise ValueError('No complete training episodes')
        self.action_space=spaces.Box(-1,1,(2 if mode=='daily' else 12,),np.float32)
        self.observation_space=spaces.Box(-10,10,(106 if mode=='daily' else 94,),np.float32)
    def _state(self):
        if self.mode=='daily':
            obs,self.proposal=self.prior.state(self.account,self.ctx['scale']);return obs
        return observation(LiquidCashView(self.account),self.ctx['scale'])
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        start=int(options['start']) if options else int(self.np_random.choice(self.starts))
        if start not in self.starts:raise ValueError('Episode outside training prefix')
        self.account=FundAccount(self.p,start,start+252,
            Costs(capital=100000,commission=.003,service=0,slippage=float(self.np_random.choice([.0005,.001]))),
            universal=False,parking=self.parking)
        return self._state(),{}
    def step(self,action):
        a=self.account
        if self.mode=='daily':wanted=decide(LiquidCashView(a),self.proposal,action)
        else:wanted=trade_target(LiquidCashView(a),decode(self.p,a.i,action,self.temperature))
        reward=0.
        for k in range(1 if self.mode=='daily' else 21):
            old_dd=a.rows[-1]['drawdown'];row=a.advance(wanted if k==0 else None)
            reward+=100*(row['log_return']-self.reference[a.i]-self.penalty*max(0.,row['drawdown']-old_dd))
            if a.i>=a.end:break
        return self._state(),float(reward),a.i>=a.end,False,{'equity':row['equity']}
