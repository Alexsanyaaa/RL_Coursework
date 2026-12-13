"""Calendar candles, nominal share units, dated lots and explicit cashflow scenarios."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from research.panel import ROOT,Panel
from research.checksum import sha256


def load_base():
    meta=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf8'))
    for name,digest in meta['files'].items():
        if sha256(ROOT/'data'/name)!=digest:raise ValueError('Changed frozen teacher data')
    with np.load(ROOT/'data/panel.npz',allow_pickle=False) as z:p=Panel(**{k:z[k].copy() for k in z.files})
    p.tickers=tuple(p.tickers.tolist())
    p.dividends={int(k):[(int(j),float(v),np.datetime64(d,'D')) for j,v,d in rows]
                 for k,rows in json.loads((ROOT/'data/dividends.json').read_text(encoding='utf8')).items()}
    norm=json.loads((ROOT/'server_current/app/live/assets/six_models_20261027/normalization.json').read_text())
    scale=SimpleNamespace(**{k:np.asarray(v) if isinstance(v,list) else v for k,v in norm['stock'].items()})
    p.fx_features=np.clip((p.fx_raw-np.array(norm['fx']['mean']))/np.array(norm['fx']['std']),-5,5)
    return p,scale


def load(folder,compact=False,late_cash=False):
    folder=Path(folder);mf=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name,d in mf['files'].items():
        if sha256(folder/name)!=d:raise ValueError('Changed expanded diagnostic dataset')
    base,scale=load_base()
    with np.load(folder/'panel.npz',allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    indices=list(range(12))+[31] if compact else list(range(32))
    p=deepcopy(base);p.tickers=tuple(data['tickers'][indices]);p.opens=data['opens'][:,indices];p.closes=data['closes'][:,indices]
    p.tradable=data['tradable'][:,indices];p.eligible=data['eligible'][:,indices]
    p.daily_lots=np.where(np.isfinite(data['lots'][:,indices]),data['lots'][:,indices],1.)
    p.lots=p.daily_lots[0].copy();p.shortable=np.zeros(len(indices),bool);p.short_allowed=np.zeros_like(p.tradable)
    p.dividends={}
    for e in json.loads((folder/'dividends.json').read_text(encoding='utf8')):
        if e['col'] not in indices:continue
        col=indices.index(e['col']);p.dividends.setdefault(e['ex_index'],[]).append((col,e['amount'],np.datetime64(e['late_pay'] if late_cash else e['pay'],'D')))
    p.split_events=[]
    for j,events in json.loads((folder/'splits.json').read_text(encoding='utf8')).items():
        if int(j) in indices:
            p.split_events += [(indices.index(int(j)),np.datetime64(e.get('tradedate',e.get('date'))),e['new_per_old']) for e in events]
    p.candidate_features=data['candidate_features'];p.extra_eligible=data['eligible'][:,12:31]
    p.teacher_base=base;p.teacher_scale=scale;p.protocol=mf
    return p
