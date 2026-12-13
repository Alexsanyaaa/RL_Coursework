"""Bounded public ISS availability audit; does not build a training panel or train."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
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
from .panel import ROOT


# Explicit candidate aliases. The audit verifies their ISINs against current codes;
# this is not an exhaustive corporate-action or historical identity registry.
ALIASES = {'MTSS': 'MTSI', 'SBER': 'SBER03', 'SBERP': 'SBERP03',
           'TATN': 'RU14TATN3006', 'TATNP': 'RU14TATN3014'}
REGULAR_BOARDS = {'EQBR', 'EQNE', 'EQNL', 'EQLV', 'TQBR', 'TQBS',
                  'TQNE', 'TQNL', 'TQLV', 'SNDX'}
BASE = 'https://iss.moex.com/iss'


def records(payload, key):
    block = payload[key]
    return [dict(zip(block['columns'], row)) for row in block['data']]


def audit(out, max_seconds=60.):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + max_seconds
    context = ssl.create_default_context()
    certificate = ROOT/'server_snapshot/live/certs/russian_trusted_root_ca_pem.crt'
    if certificate.is_file():
        context.load_verify_locations(str(certificate))
    atomic_json(out/'protocol.json', dict(
        kind='Availability samples, not complete verified historical data',
        max_seconds=max_seconds, workers=4, sample_calendar_days=31,
        sources=['MOEX ISS public securities metadata and daily history'],
        candidate_aliases=ALIASES, candidate_regular_boards=sorted(REGULAR_BOARDS),
        earliest_selection='Earliest reported regular board among current code and ISIN-verified known alias',
        validity='Positive close, plus positive open and volume for shares; full session 3',
        training_started=False, server_contacted=False, credentials_used=False,
        limitations=['Not an exhaustive search of old codes',
                     'No dividend, lot, split, gap or board-transition certification',
                     'No reconstruction of a historically investable universe']))

    def fetch(name, path, params):
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Availability audit deadline reached')
        url = BASE+path+'?'+urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, context=context, timeout=min(15., remaining)) as response:
            payload = json.load(response)
        atomic_json(out/'raw'/f'{name}.json', dict(url=url, response=payload))
        return payload

    with np.load(ROOT/'data/panel.npz', allow_pickle=False) as frozen:
        tickers = list(frozen['tickers'][:-1])
        local = {}
        for j, ticker in enumerate(tickers):
            tradable = np.flatnonzero(frozen['tradable'][:, j])
            eligible = np.flatnonzero(frozen['eligible'][:, j])
            local[str(ticker)] = dict(
                local_first_quote=str(frozen['dates'][tradable[0]]) if len(tradable) else None,
                local_first_eligible=str(frozen['dates'][eligible[0]]) if len(eligible) else None)
        local_dates = [str(frozen['dates'][0]), str(frozen['dates'][-1])]
    symbols = [str(x) for x in tickers]+['IMOEX']
    codes = symbols+list(ALIASES.values())

    def metadata(code):
        payload = fetch('metadata_'+code, f'/securities/{code}.json',
                        {'iss.meta': 'off', 'iss.only': 'description,boards'})
        description = {row['name']: row['value'] for row in records(payload, 'description')}
        return code, (description, records(payload, 'boards'))

    with ThreadPoolExecutor(max_workers=4) as pool:
        meta = dict(pool.map(metadata, codes))
    board_rows, candidates = [], []
    for symbol in symbols:
        description, boards = meta[symbol]
        selected_codes = [symbol]
        alias = ALIASES.get(symbol)
        if alias:
            old_description, _ = meta[alias]
            if not description.get('ISIN') or description['ISIN'] != old_description.get('ISIN'):
                raise ValueError(f'Unverified historical alias: {symbol} / {alias}')
            selected_codes.append(alias)
        choices = []
        for code in selected_codes:
            for board in meta[code][1]:
                if board['boardid'] not in REGULAR_BOARDS or not board.get('history_from'):
                    continue
                item = dict(symbol=symbol, source_code=code, isin=meta[code][0].get('ISIN'),
                            board=board['boardid'], first_metadata=board['history_from'],
                            last_metadata=board['history_till'])
                board_rows.append(item)
                choices.append(item)
        if not choices:
            raise ValueError(f'No regular history metadata for {symbol}')
        candidates.append(min(choices, key=lambda item: (item['first_metadata'], item['board'])))

    def sample(item):
        symbol, code, board = item['symbol'], item['source_code'], item['board']
        market = 'index' if symbol == 'IMOEX' else 'shares'
        start = date.fromisoformat(item['first_metadata'])
        payload = fetch(f'sample_{code}_{board}',
            f'/history/engines/stock/markets/{market}/boards/{board}/securities/{code}.json',
            {'from': start.isoformat(), 'till': (start+timedelta(days=31)).isoformat(),
             'iss.meta': 'off', 'iss.only': 'history,history.cursor'})
        rows = records(payload, 'history')
        # No implicit truncation if ISS changes pagination. This is one small window.
        cursor = records(payload, 'history.cursor')
        if cursor and cursor[0]['TOTAL'] > len(rows):
            raise ValueError('Sample unexpectedly requires pagination')
        valid = [r for r in rows if str(r.get('TRADINGSESSION')) == '3'
                 and (r.get('CLOSE') or 0) > 0
                 and (market == 'index' or ((r.get('OPEN') or 0) > 0 and (r.get('VOLUME') or 0) > 0))]
        return dict(**item, sample_rows=len(rows), valid_sample_rows=len(valid),
                    first_confirmed_valid_sample=min((r['TRADEDATE'] for r in valid), default=None),
                    alias_isin_verified=code != symbol,
                    **local.get(symbol, {}), complete_training_data=False)

    with ThreadPoolExecutor(max_workers=4) as pool:
        coverage = pd.DataFrame(list(pool.map(sample, candidates)))
    atomic_csv(coverage, out/'coverage.csv')
    atomic_csv(pd.DataFrame(board_rows), out/'boards.csv')
    atomic_json(out/'completed.json', dict(symbols=len(symbols),
        all_samples_positive=bool((coverage.valid_sample_rows > 0).all()),
        frozen_panel_dates=local_dates, current_training_start='2015-01-01',
        training_started=False, server_contacted=False,
        elapsed_seconds=max_seconds-max(0., deadline-time.monotonic())))
    files = sorted(p for p in out.rglob('*') if p.is_file())
    atomic_json(out/'manifest.json', dict(files={p.relative_to(out).as_posix(): sha256(p) for p in files}))
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=60.)
    args = parser.parse_args()
    result = audit(args.out, args.max_seconds)
    print(result[['symbol', 'source_code', 'board', 'first_confirmed_valid_sample']].to_string(index=False))


if __name__ == '__main__':
    main()
