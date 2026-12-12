"""Minimal panel snapshot (npz + json, no pickle) for running the package away from the research tree."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ARRAYS=('closes','opens','eligible','tradable','market_features','fx_raw','calendar_features','rate','daily_lots')


def save(p,out,last='2026-10-20'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);n=int(np.searchsorted(p.dates,np.datetime64(last),side='right'))
    np.savez_compressed(out/'panel.npz',dates=p.dates[:n].astype('datetime64[D]').astype(str),tickers=np.asarray(p.tickers).astype(str),**{a:getattr(p,a)[:n] for a in ARRAYS})
    ev=dict(dividends={str(i):[[int(j),float(a),str(d)] for j,a,d in rows] for i,rows in p.dividends.items() if i<n},
            split_events=[[int(j),str(d),float(f)] for j,d,f in p.split_events if d<=np.datetime64(last)])
    (out/'events.json').write_text(json.dumps(ev),encoding='utf8')


def load(path):
    path=Path(path);z=np.load(path/'panel.npz',allow_pickle=False);ev=json.loads((path/'events.json').read_text(encoding='utf8'))
    p=SimpleNamespace(dates=z['dates'].astype('datetime64[D]'),tickers=list(z['tickers']),**{a:z[a] for a in ARRAYS})
    p.dividends={int(i):[(j,a,np.datetime64(d)) for j,a,d in rows] for i,rows in ev['dividends'].items()}
    p.split_events=[(j,np.datetime64(d),f) for j,d,f in ev['split_events']];return p
