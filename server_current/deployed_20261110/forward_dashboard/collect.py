"""Read-only market data collector; never submits or modifies broker orders."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time

from live.api import SandboxAPI, value


def collect(state, api):
    with closing(sqlite3.connect((state/'journal.sqlite').resolve().as_uri()+'?mode=ro', uri=True)) as db:
        row = db.execute("SELECT value FROM kv WHERE key='instruments'").fetchone()
        instruments = json.loads(row[0]) if row else {}
    if not instruments: return {}
    prices = api.call('MarketDataService','GetLastPrices',{'instrumentId':[v['uid'] for v in instruments.values()]})
    by_uid = {p['instrumentUid']:p for p in prices.get('lastPrices',[]) if p.get('instrumentUid')}
    result = {}
    for ticker, instrument in instruments.items():
        row = by_uid.get(instrument['uid'])
        if not row or not row.get('price'): continue
        result[ticker] = dict(price=float(value(row['price'])), time=row.get('time'))
        if not instrument.get('apiTradeAvailableFlag', True): continue
        book = api.call('MarketDataService','GetOrderBook',dict(instrumentId=instrument['uid'],depth=1))
        if book.get('instrumentUid')!=instrument['uid']: continue
        result[ticker].update(previous_close=float(value(book.get('closePrice',{}))), close_time=book.get('closePriceTs'))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); args.out.parent.mkdir(parents=True,exist_ok=True)
    api=SandboxAPI()
    while True:
        try:
            quotes=collect(args.state,api)
            if not quotes: raise RuntimeError('Ещё нет списка инструментов')
            data=dict(updated_at=datetime.now(timezone.utc).isoformat(),quotes=quotes,error=None)
            temp=args.out.with_suffix('.tmp')
            temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            os.replace(temp,args.out)
            print('Market snapshot updated',flush=True)
        except Exception as exc:
            # Preserve the last successful snapshot and explicitly mark failure.
            try: data=json.loads(args.out.read_text(encoding='utf-8'))
            except (OSError,ValueError): data=dict(quotes={},updated_at=None)
            data['error']='Не удалось обновить котировки ('+type(exc).__name__+')'
            temp=args.out.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8');os.replace(temp,args.out)
            print(data['error'],flush=True)
        time.sleep(120)


if __name__=='__main__':main()
