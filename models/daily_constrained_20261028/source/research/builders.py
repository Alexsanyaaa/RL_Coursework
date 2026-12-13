import numpy as np
import torch
from stable_baselines3 import PPO,SAC,TD3
from stable_baselines3.common.noise import NormalActionNoise
from types import SimpleNamespace
INTERVAL=21
def spec(name):return SimpleNamespace(cls={'ppo':PPO,'sac':SAC,'td3':TD3}[name])

def build_daily(algo,env,seed):
    common=dict(seed=seed,device='cpu',verbose=0,gamma=.999,learning_rate=1e-4)
    if algo=='ppo':
        model=PPO('MlpPolicy',env,**common,n_steps=256,batch_size=64,n_epochs=5,ent_coef=.002,
            target_kl=.03,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),log_std_init=-1))
        head=model.policy.action_net;bias=np.array([.5,.9])
    else:
        extra=dict(ent_coef='auto_0.02') if algo=='sac' else dict(action_noise=NormalActionNoise(np.zeros(2),np.full(2,.15)))
        model={'sac':SAC,'td3':TD3}[algo]('MlpPolicy',env,**common,buffer_size=20000,learning_starts=128,
            batch_size=64,train_freq=1,gradient_steps=1,policy_kwargs=dict(net_arch=[64,64]),**extra)
        head=model.actor.mu if algo=='sac' else next(m for m in reversed(list(model.actor.mu.children())) if isinstance(m,torch.nn.Linear))
        bias=np.arctanh([.5,.9])
    with torch.no_grad():
        head.weight.zero_();head.bias.copy_(torch.as_tensor(bias,dtype=head.bias.dtype))
    if algo=='td3':model.actor_target.load_state_dict(model.actor.state_dict())
    return model

def build_periodic21(algo,env,seed,steps):
    shared=dict(seed=seed,device='cpu',verbose=0,gamma=.999**INTERVAL)
    if algo=='ppo':
        return PPO('MlpPolicy',env,**shared,learning_rate=2e-4,n_steps=min(512,steps),batch_size=128,
            n_epochs=10,gae_lambda=.95,clip_range=.2,ent_coef=.005,target_kl=.03,
            policy_kwargs=dict(net_arch=dict(pi=[128,64],vf=[128,64]),log_std_init=-1))
    extra=(dict(ent_coef='auto_0.05',policy_kwargs=dict(net_arch=[128,64])) if algo=='sac' else
        dict(policy_delay=2,target_policy_noise=.2,target_noise_clip=.5,
             action_noise=NormalActionNoise(np.zeros(12),np.full(12,.15)),policy_kwargs=dict(net_arch=[128,64])))
    return spec(algo).cls('MlpPolicy',env,**shared,learning_rate=1e-4,buffer_size=min(100000,max(2048,steps)),
        learning_starts=min(4096,max(128,steps//8)),batch_size=256,tau=.005,train_freq=1,gradient_steps=1,**extra)
