"""Torch-free and CatBoost-free inference for the weekly allocator ensembles (NumPy only).

Actors: exported weights of SB3 SAC / TD3 / PPO actors (deterministic action).
Forecast: CatBoost oblivious-tree model exported to JSON, evaluated here.
Decision: mean of member expert mixes, as research.short_horizon.walk_forward.Mean.
"""
import numpy as np


def _relu(x):return np.maximum(x,0.)


class Actor:
    """kind: sac -> tanh(W3 relu(W2 relu(W1 x))); td3 -> same; ppo -> clip(W3 tanh(W2 tanh(W1 x)), -1, 1)."""
    def __init__(self,path):
        z=np.load(path,allow_pickle=False);self.kind=str(z['kind']);self.W=[z[f'w{k}'] for k in range(3)];self.b=[z[f'b{k}'] for k in range(3)]

    def __call__(self,obs):
        x=np.asarray(obs,np.float32).astype(np.float64)
        act=_relu if self.kind in ('sac','td3') else np.tanh
        for k in range(2):x=act(self.W[k]@x+self.b[k])
        y=self.W[2]@x+self.b[2]
        return np.tanh(y) if self.kind in ('sac','td3') else np.clip(y,-1,1)
