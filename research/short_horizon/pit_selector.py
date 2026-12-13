"""Shared pieces of the 31-stock recipe: panel with causal stock features, issuer map, RL model factory.

Data: the verified 31-stock panel (dividends, splits, lots) cut at a date; per stock tr21, tr63, tr252,
vol63, trailing-12m dividend yield, preferred-share flag; daily total returns for the reward basket.
create(): PPO/SAC/TD3 with the common hyperparameters (stable-baselines3).
"""
import numpy as np
from stable_baselines3 import PPO,SAC,TD3
from stable_baselines3.common.noise import NormalActionNoise
from research.panel import ROOT
from research.shared_expansion.run import panel_until
from research.production_expansion.env import bounds
from research.forecast_signal.data import build,events
from .ensembles import daily_total_returns
DATA=ROOT/'data/expanded_history_lot_scenario_20261103'
ISSUER={'SBERP':'SBER','TATNP':'TATN','RTKMP':'RTKM','SNGSP':'SNGS'}
PREF={'SBERP','TATNP','RTKMP','SNGSP','TRNFP'}
INTERVAL=21
TRAIN=('2015-01-01','2019-12-31')
CLASSES={'ppo':PPO,'sac':SAC,'td3':TD3}


class Data:
    """Panel and causal features (built once)."""
    def __init__(self,cut='2026-10-20'):
        p=panel_until(DATA,cut);self.p=p;self.tickers=list(p.tickers[:31]);n=len(p.dates)
        f=build(p);get=lambda c:f.values[:,:,f.names.index(c)]
        div,_=events(p);price=np.where(p.closes[:,:31]>0,p.closes[:,:31],np.nan)
        cum=np.cumsum(div,axis=0);dy=np.zeros((n,31));dy[252:]=(cum[252:]-cum[:-252])/price[252:]
        self.stock=np.stack([get('tr21'),get('tr63'),get('tr252'),get('vol63'),np.nan_to_num(np.clip(dy,0,.5)),
                             np.tile([t in PREF for t in self.tickers],(n,1)).astype(float)],axis=-1)
        a,b=bounds(p,*TRAIN);x=self.stock[a:b+1].reshape(-1,self.stock.shape[-1]);mask=p.eligible[a:b+1,:31].reshape(-1)
        self.mean=x[mask].mean(0);self.std=np.maximum(x[mask].std(0),1e-6);self.mean[-1]=0;self.std[-1]=1
        m=p.market_features;self.mmean=m[a:b+1].mean(0);self.mstd=np.maximum(m[a:b+1].std(0),1e-6)
        self.R=daily_total_returns(p)


def create(algo,env,seed,ppo_epochs=20):
    kw=dict(seed=seed,device='cpu',verbose=0,learning_rate=1e-4,gamma=.999**INTERVAL)
    if algo=='ppo':return PPO('MlpPolicy',env,**kw,n_steps=250,batch_size=50,n_epochs=ppo_epochs,policy_kwargs=dict(net_arch=dict(pi=[128,64],vf=[128,64]),log_std_init=-1.))
    extra=dict(ent_coef='auto_0.01') if algo=='sac' else dict(action_noise=NormalActionNoise(np.zeros(env.action_space.shape[0]),np.full(env.action_space.shape[0],.1)))
    return CLASSES[algo]('MlpPolicy',env,**kw,buffer_size=20000,learning_starts=64,batch_size=64,train_freq=1,gradient_steps=1,policy_kwargs=dict(net_arch=[128,64]),**extra)
