"""Bounded read-only download of actual fund candles into a NEW run directory."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import pandas as pd

from .checksum import sha256
from .fund_catalog import local_token, tls_context
from .io import atomic_csv, atomic_json


ENDPOINT = 'https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.MarketDataService/GetCandles'


def quotation(value):
    return int(value.get('units', 0))+int(value.get('nano', 0))/1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--symbols', nargs='+', default=['TRUR', 'TMOS', 'TGLD', 'TBRU', 'TOFZ', 'TSAV'])
    parser.add_argument('--end', default='2026-10-20')
    parser.add_argument('--max-seconds', type=float, default=120)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    token = local_token(args.env_file)
    if not token:
        parser.error('Local INVEST_TOKEN missing; no credential contents are logged')
    catalog = pd.read_csv(args.catalog/'funds.csv')
    context = tls_context()
    deadline = time.monotonic()+args.max_seconds
    endpoint_end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)+timedelta(days=1)
    atomic_json(args.out/'protocol.json', dict(symbols=args.symbols, end=args.end,
        endpoint=ENDPOINT, catalog_sha256=sha256(args.catalog/'funds.csv'),
        history_policy='Actual candles for exact current UID only; no proxies/backfill. '
            'first1dayCandleDate is metadata, not proof of historical account access. '
            'Dataset is separate from frozen stock/TMON panel; no model or baseline changes.',
        live_modified=False, orders_sent=False))
    summaries = []
    for symbol in args.symbols:
        candidates = catalog[(catalog.symbol == symbol) & (catalog.catalog_candidate == True)]
        if len(candidates) != 1:
            raise ValueError(f'Expected one unambiguous API candidate for {symbol}')
        item = candidates.iloc[0]
        start = datetime.fromisoformat(item.first1dayCandleDate.replace('Z', '+00:00')).replace(hour=0, minute=0, second=0)
        records = []
        requests = 0
        while start < endpoint_end:
            if time.monotonic()+2 >= deadline:
                raise TimeoutError('Bounded fund download; completed symbols retained')
            stop = min(start+timedelta(days=364), endpoint_end)
            body = dict(instrumentId=item.uid, from_=start.isoformat(), to=(stop-timedelta(seconds=1)).isoformat(),
                        interval='CANDLE_INTERVAL_DAY')
            body['from'] = body.pop('from_')
            request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(request, timeout=min(20, deadline-time.monotonic()), context=context) as response:
                    payload = json.load(response)
            except urllib.error.HTTPError as error:
                raise RuntimeError(f'Fund candle request HTTP{error.code}; credential/body suppressed') from None
            for candle in payload.get('candles', []):
                records.append(dict(date=candle['time'][:10], time=candle['time'],
                    **{key: quotation(candle[key]) for key in ['open', 'high', 'low', 'close']},
                    volume=int(candle['volume']), is_complete=candle.get('isComplete', False)))
            requests += 1
            start = stop
            time.sleep(.55)
        frame = pd.DataFrame(records, columns=['date', 'time', 'open', 'high', 'low', 'close', 'volume', 'is_complete'])
        frame = frame.sort_values('time').drop_duplicates('time')
        if not frame.empty and ((frame[['open','high','low','close']] <= 0).any().any() or
                                (frame.high < frame.low).any()):
            raise ValueError('Invalid fund prices')
        path = args.out/f'{symbol}.csv'
        atomic_csv(frame, path)
        summaries.append(dict(symbol=symbol, ticker=item.ticker, uid=item.uid, class_code=item.classCode,
            isin=item['isin'], lot=int(item.lot), metadata_first=item.first1dayCandleDate,
            first_observed=frame.date.min() if len(frame) else None,
            last_observed=frame.date.max() if len(frame) else None,
            rows=len(frame), requests=requests, sha256=sha256(path)))
        atomic_json(args.out/'manifest.json', dict(instruments=summaries, live_modified=False))
        print(symbol, len(frame), 'actual candles', flush=True)
    atomic_json(args.out/'completed.json', dict(symbols=len(summaries), live_modified=False))


if __name__ == '__main__':
    main()
