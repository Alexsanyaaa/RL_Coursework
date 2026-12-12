"""Read-only snapshot helpers, isolated from research/training dependencies."""
import json
import pickle
import re
from pathlib import Path
import numpy as np
import pandas as pd
from train.freeze import sha256

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT/'results_fresh_window_20261020'
FX = ROOT/'data_active_equity'


def frozen_panel():
    metadata=json.loads((FROZEN/'data_manifest.json').read_text(encoding='utf-8'))
    if sha256(FROZEN/'panel.pkl') != metadata['panel_sha256']:
        raise ValueError('Frozen market snapshot changed')
    with (FROZEN/'panel.pkl').open('rb') as stream: panel=pickle.load(stream)
    manifest=json.loads((FX/'manifest.json').read_text())
    if sha256(FX/'usd_rub.csv') != manifest['usd_sha256']:
        raise ValueError('Frozen FX snapshot changed')
    frame=pd.read_csv(FX/'usd_rub.csv',parse_dates=['date'])
    fx=frame.set_index('date').usd_rub.reindex(pd.DatetimeIndex(panel.dates),method='ffill')
    if fx.isna().any() or (fx<=0).any(): raise ValueError('Missing frozen FX')
    log=np.log(fx); panel.fx_raw=np.nan_to_num(np.c_[log.diff(20),log.diff(60)],nan=0.)
    phase=2*np.pi*(pd.DatetimeIndex(panel.dates).dayofyear.to_numpy()-1)/365.25
    panel.calendar_features=np.c_[np.sin(phase),np.cos(phase)]
    return panel


def history_frame(path):
    obj=json.loads(path.read_text(encoding='utf-8')); block=obj['history']
    frame=pd.DataFrame(block['data'],columns=block['columns'])
    cursor=dict(zip(obj['history.cursor']['columns'],obj['history.cursor']['data'][0]))
    if len(frame)!=cursor['TOTAL']: raise ValueError('Incomplete frozen pagination')
    frame=frame.rename(columns={'TRADEDATE':'date','OPEN':'open','CLOSE':'close','VALUE':'value','VOLUME':'volume'})
    frame['date']=pd.to_datetime(frame.date)
    if frame.empty or frame.date.duplicated().any(): raise ValueError('Invalid frozen dates')
    return frame.sort_values('date')


def rates_frame(path):
    pairs=re.findall(r'<td>\s*(\d{2}\.\d{2}\.\d{4})\s*</td>\s*<td>\s*(\d+,\d+)\s*</td>',path.read_text(encoding='utf-8',errors='replace'))
    frame=pd.DataFrame([(pd.to_datetime(d,format='%d.%m.%Y'),float(v.replace(',','.'))) for d,v in pairs],columns=['date','key_rate']).sort_values('date')
    if frame.empty or frame.date.duplicated().any() or (frame.key_rate<=0).any(): raise ValueError('Invalid frozen key rates')
    return frame


def dividend_extension():
    events=json.loads((ROOT/'portfolio_transfer/dividends.json').read_text(encoding='utf-8'))
    for ticker in ('TATN','TATNP'):
        row=['2026-10-12','2026-10-13',32.88]
        if row not in events[ticker]: events[ticker].append(row)
    events['LQDT']=[]
    return events,dict(frozen_coverage=['2026-09-04','2026-10-20'])
