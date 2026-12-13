from pathlib import Path
import json
import numpy as np
from .actor import Actor
from .checksum import sha256
from .features import observation,decode,LiquidCashView
from .panel import ROOT


def manifest(folder):
    """Check every listed file that is present; actor weights (.npz) must be present.

    For the 2023-2025 folds only the actor weights are kept in main; their SB3 training
    checkpoints (.zip) stay in the branch archive/full-research-20261118."""
    folder=Path(folder);record=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name,digest in record['files'].items():
        path=folder/name
        if Path(name).name!=name:raise ValueError(f'Changed model artifact: {path}')
        if not path.exists() and not name.endswith('.npz'):continue
        if sha256(path)!=digest:raise ValueError(f'Changed model artifact: {path}')
    return record


class ActorPolicy:
    def __init__(self,path,layers,inputs,outputs):self.actor=Actor(path,layers,inputs,outputs)
    def predict(self,obs,deterministic=True):return self.actor.predict(obs).astype(np.float32),None


class Prior:
    def __init__(self,algorithm,forecast=2026):
        folder=ROOT/'models/periodic21'/str(forecast)/algorithm
        self.definition=manifest(folder);self.temperature=self.definition['temperature']
        self.actors=[ActorPolicy(folder/x['file'],x['layers'],94,12) for x in self.definition['actors']]
        if len(self.actors)!=8:raise ValueError('Eight frozen stock actors required')
    def state(self,account,scale,ranks=None):
        base=observation(LiquidCashView(account),scale,ranks)
        action=np.stack([actor.predict(base)[0] for actor in self.actors]).mean(0)
        proposal=decode(account.p,account.i,action,self.temperature)
        return np.r_[base,proposal[:12]].astype(np.float32),proposal


def daily_controller(algorithm):
    folder=ROOT/'models/daily'/algorithm;d=manifest(folder)
    return ActorPolicy(folder/'controller.npz',d['controller_layers'],106,2)
