"""Frozen learned actors, evaluated with NumPy only on the forward server."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from live.features import observation, trade_target, decode, LiquidCashView
from live.ledger import AccountView
from train.freeze import sha256

ROOT=Path(__file__).resolve().parents[1]
ROLES=('sac_primary','ppo_reference','td3_reference','buy_hold','ppo_daily','sac_daily','td3_daily')


def bundle_path():
    return Path(os.environ.get('VKR_POLICY_BUNDLE',ROOT/'live/assets/six_models_20261027'))


def manifest():
    path=bundle_path()/'manifest.json'
    if not path.exists():
        raise ValueError('Нет экспортированного ансамбля. Выполните python -m scripts.export_forward_policies')
    record=json.loads(path.read_text(encoding='utf-8'))
    if record.get('roles')!=list(ROLES) or record.get('vintage')!=2026:
        raise ValueError('Неподходящая версия forward-ансамбля')
    for name,digest in record['files'].items():
        if Path(name).name!=name or sha256(bundle_path()/name)!=digest:
            raise ValueError('Изменены экспортированные веса или нормализация')
    return record


class NumpyActor:
    def __init__(self,path,layers,inputs=94,outputs=12):
        with np.load(path,allow_pickle=False) as archive:
            self.arrays={key:archive[key] for key in archive.files}
        self.layers=layers;self.inputs=inputs;self.outputs=outputs

    def predict(self,obs,deterministic=True):
        x=np.asarray(obs,dtype=np.float32)
        if x.shape[-1]!=self.inputs or not np.isfinite(x).all(): raise ValueError('Invalid94-input observation')
        for layer in self.layers:
            kind=layer['op']
            if kind=='linear': x=x@self.arrays[layer['weight']].T+self.arrays[layer['bias']]
            elif kind=='tanh': x=np.tanh(x)
            elif kind=='relu': x=np.maximum(x,0)
            elif kind=='clip': x=np.clip(x,-1,1)
            else: raise ValueError('Unsupported exported activation')
        if x.shape[-1]!=self.outputs or not np.isfinite(x).all(): raise ValueError('Invalid learned actions')
        return x.astype(np.float32),None


class Policies:
    def __init__(self,panel):
        self.definition=manifest()
        norm=json.loads((bundle_path()/'normalization.json').read_text())
        self.scale=SimpleNamespace(**{k:np.asarray(v) if isinstance(v,list) else v for k,v in norm['stock'].items()})
        self.fx_mean=np.asarray(norm['fx']['mean']); self.fx_std=np.asarray(norm['fx']['std'])
        if str(panel.dates[self.scale.end])!=norm['training_end']:
            raise ValueError('Историческая граница нормализации изменилась')
        self.models={};self.controllers={}
        from live.daily_candidate import market_reference
        self.reference=market_reference(panel)
        self.candidate_path=ROOT/'live/assets/daily_ensemble_20261028'
        candidate_file=self.candidate_path/'export.json'
        self.candidate_hash=sha256(candidate_file)
        self.candidate=json.loads(candidate_file.read_text(encoding='utf8'))
        self.liquid={}
        for role,definition in self.definition['policies'].items():
            self.models[role]=[NumpyActor(bundle_path()/item['file'],item['layers']) for item in definition['actors']]
            if definition.get('mode')=='daily':
                items=self.candidate['models'][role.split('_')[0]]
                if len(items)!=4:raise ValueError('Expected four daily actors')
                for item in items:
                    if Path(item['file']).name!=item['file'] or sha256(self.candidate_path/item['file'])!=item['sha256']:raise ValueError('Changed daily actor')
                self.controllers[role]=[NumpyActor(self.candidate_path/item['file'],item['layers'],106,2) for item in items]

    def targets(self,store,panel,role,asof):
        panel.fx_features=np.clip((panel.fx_raw-self.fx_mean)/self.fx_std,-5,5)
        account=AccountView(store,role,panel,asof); view=LiquidCashView(account)
        if role=='buy_hold':
            weights=np.zeros(len(panel.tickers)); ids=np.flatnonzero(panel.eligible[account.i,:12])
            if len(ids):weights[ids]=1/len(ids)
            return weights,None
        obs=observation(view,self.scale)
        if obs.shape!=(94,) or not np.isfinite(obs).all(): raise ValueError('Некорректные94признака агента')
        action=np.stack([actor.predict(obs)[0] for actor in self.models[role]]).mean(0).astype(np.float32)
        definition=self.definition['policies'][role]
        proposal=decode(panel,account.i,action,definition['temperature'])
        if definition.get('mode')=='daily':
            obs=np.r_[obs,proposal[:12]].astype(np.float32)
            if store.get('config').get('daily_candidate_sha256')!=self.candidate_hash:raise ValueError('Unapproved daily ensemble')
            control=np.stack([c.predict(obs)[0] for c in self.controllers[role]]).mean(0).astype(np.float32)
            funded=bool(store.db.execute("SELECT 1 FROM events WHERE role=? AND kind='fill' AND ticker NOT IN ('LQDT','TGLD@') AND qty>0 LIMIT 1",(role,)).fetchone())
            from live.daily_candidate import target
            weights,liquid=target(panel,account,proposal,control,role,self.reference,funded)
            self.liquid[(role,asof)]=liquid
        else:weights=trade_target(view,proposal)
        return weights,hashlib.sha256(obs.tobytes()).hexdigest()
