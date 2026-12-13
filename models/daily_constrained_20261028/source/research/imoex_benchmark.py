"""One fixed passive benchmark: official IMOEX price-index history, no funds or policy."""
import argparse
import json
from pathlib import Path
import ssl
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .checksum import sha256
from .io import atomic_csv, atomic_json
from .metrics import _sharpe
from .panel import ROOT

ENDPOINT='https://iss.moex.com/iss/history/engines/stock/markets/index/boards/SNDX/securities/IMOEX.json'
DEFAULT_HISTORY=ROOT/'data/imoex_snapshot_20261026'


def fetch(out,end='2026-10-20',max_seconds=60,start_date='2022-12-01'):
    out=Path(out)
    if out.exists():
        raise ValueError('Use a new index-history directory')
    context=ssl.create_default_context()
    root=ROOT/'server_snapshot/live/certs/russian_trusted_root_ca_pem.crt'
    if root.is_file():
        context.load_verify_locations(str(root))
    deadline=time.monotonic()+max_seconds
    records=[]
    start=0
    hashes={}
    while True:
        if time.monotonic()>=deadline:
            raise TimeoutError('Bounded IMOEX fetch stopped')
        params={'from':start_date,'till':end,'start':start,'iss.meta':'off','iss.only':'history,history.cursor'}
        url=ENDPOINT+'?'+urllib.parse.urlencode(params)
        with urllib.request.urlopen(url,context=context,timeout=max(1,min(20,deadline-time.monotonic()))) as response:
            payload=json.load(response)
        page=out/f'raw_page_{start}.json'
        atomic_json(page,payload)
        hashes[page.name]=sha256(page)
        block=payload['history']
        rows=[dict(zip(block['columns'],row)) for row in block['data']]
        if not rows:
            break
        records.extend(rows)
        cursor=payload['history.cursor']
        info=dict(zip(cursor['columns'],cursor['data'][0]))
        start+=len(rows)
        if start>=info['TOTAL']:
            break
        time.sleep(.1)
    frame=pd.DataFrame(records)
    if set(frame.SECID)!={'IMOEX'} or set(frame.BOARDID)!={'SNDX'}:
        raise ValueError('Expected official IMOEX index, never the MOEX stock')
    # Session3 is the published whole trading-day summary in this history endpoint.
    frame=frame[frame.TRADINGSESSION.astype(str)=='3'].sort_values('TRADEDATE')
    if frame.TRADEDATE.duplicated().any() or frame.empty or frame.CLOSE.isna().any() or (frame.CLOSE<=0).any():
        raise ValueError('Invalid/ambiguous official index history')
    clean=frame[['TRADEDATE','SECID','BOARDID','OPEN','HIGH','LOW','CLOSE','TRADINGSESSION']].copy()
    atomic_csv(clean,out/'IMOEX.csv')
    hashes['IMOEX.csv']=sha256(out/'IMOEX.csv')
    atomic_json(out/'manifest.json',dict(symbol='IMOEX',board='SNDX',source=ENDPOINT,
        first=clean.TRADEDATE.min(),last=clean.TRADEDATE.max(),rows=len(clean),files=hashes,
        type='Official price index; no dividend reinvestment, funds, brokerage/slippage or decisions',
        historical_data_only=True,server_contacted=False))
    return clean


def load_history(folder=DEFAULT_HISTORY):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    if manifest['symbol']!='IMOEX' or sha256(folder/'IMOEX.csv')!=manifest['files']['IMOEX.csv']:
        raise ValueError('Changed or wrong benchmark history')
    return pd.read_csv(folder/'IMOEX.csv')


def year_result(panel,year,history,capital=100000.):
    start,end=panel.period(year)
    dates=pd.DatetimeIndex(pd.to_datetime(panel.dates[start:end+1])).as_unit('ns')
    observed=history[['TRADEDATE','CLOSE']].copy()
    observed['source_date']=pd.to_datetime(observed.TRADEDATE).astype('datetime64[ns]')
    observed=observed.sort_values('source_date')
    aligned=pd.merge_asof(pd.DataFrame({'date':dates}),observed[['source_date','CLOSE']],
                          left_on='date',right_on='source_date',direction='backward')
    if aligned.CLOSE.isna().any() or (aligned.source_date>aligned.date).any():
        raise ValueError('Index quote unavailable without reading the future')
    level=aligned.CLOSE.to_numpy(float)
    equity=capital*level/level[0]
    returns=np.diff(np.log(level))
    days=np.diff(dates.to_numpy())/np.timedelta64(1,'D')
    rf=np.log1p(panel.rate[start:end]*days/365)
    m=dict(total_return=float(equity[-1]/capital-1),excess_sharpe=_sharpe(returns-rf),
           max_drawdown=float((1-equity/np.maximum.accumulate(equity)).max()),
           year=year,first_source_date=str(aligned.source_date.iloc[0].date()),
           last_source_date=str(aligned.source_date.iloc[-1].date()),capital=capital,
           commission_rub=0.,slippage_rub=0.,funds_used=False,learning_used=False,
           zero_return_marks_on_closed_index_days=int((aligned.source_date.iloc[1:].to_numpy()==aligned.source_date.iloc[:-1].to_numpy()).sum()))
    log=pd.DataFrame(dict(date=dates.strftime('%Y-%m-%d'),index_source_date=aligned.source_date.dt.strftime('%Y-%m-%d'),
        index_close=level,equity=equity,log_return=np.r_[0.,returns],rf=np.r_[0.,rf],
        drawdown=1-equity/np.maximum.accumulate(equity)))
    return log,m


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--end',default='2026-10-20')
    parser.add_argument('--start',default='2022-12-01')
    parser.add_argument('--max-seconds',type=float,default=60)
    args=parser.parse_args()
    result=fetch(args.out,args.end,args.max_seconds,args.start)
    print('IMOEX official history:',len(result),'rows;',result.TRADEDATE.min(),'through',result.TRADEDATE.max())


if __name__=='__main__':
    main()
