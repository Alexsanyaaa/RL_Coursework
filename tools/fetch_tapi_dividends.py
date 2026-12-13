"""Дивиденды по всем бумагам расширенной корзины через T-Invest API (только чтение).

ISS Мосбиржи больше не отдаёт дивиденды бесплатно (эндпоинт возвращает только описание
бумаги), поэтому источник — справочник брокера: дата отсечки, последний день покупки,
дата выплаты, сумма на акцию. Используются только методы InstrumentsService
(FindInstrument, GetInstrumentBy, GetDividends); счета и заявки не затрагиваются,
токен не сохраняется.

Запуск из корня проекта:
    .venv-review\\Scripts\\python.exe -m tools.fetch_tapi_dividends
"""
import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import certifi
from dotenv import dotenv_values
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT/'server_current/app/live/certs'
ENDPOINT = 'https://sandbox-invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.InstrumentsService/'
EXTRA = ['YNDX', 'FIVE', 'TCSG', 'MAIL', 'HHRU', 'CIAN', 'AGRO', 'QIWI', 'POLY', 'MTSI']


def session(credentials):
    token = dotenv_values(credentials).get('INVEST_TOKEN', '').strip()
    if not token:
        raise SystemExit(f'В {credentials} нет INVEST_TOKEN')
    bundle = certifi.contents()
    sources = CERTS/'sources.json'
    if sources.exists():
        for name, entry in json.loads(sources.read_text(encoding='utf8')).items():
            raw = (CERTS/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise SystemExit('Изменён сертификат в server_current/app/live/certs')
            bundle += '\n'+raw.decode('ascii')
    fd, path = tempfile.mkstemp(suffix='.pem'); os.close(fd)
    Path(path).write_text(bundle, encoding='ascii')
    s = requests.Session(); s.verify = path
    s.headers.update({'Authorization': 'Bearer '+token, 'x-app-name': 'vkr.universe.dividends'})
    return s


def call(s, method, body):
    for attempt in range(5):
        time.sleep(.2)
        try:
            r = s.post(ENDPOINT+method, json=body, timeout=(10, 30))
        except requests.RequestException:
            time.sleep(2*(attempt+1)); continue
        if r.status_code == 429:
            time.sleep(5*(attempt+1)); continue
        if r.status_code != 200:
            return None, f'{method}: HTTP {r.status_code} {r.text[:120]}'
        return r.json(), None
    return None, f'{method}: нет ответа'


def instrument(s, ticker, isin=None):
    data, err = call(s, 'GetInstrumentBy', {'idType': 'INSTRUMENT_ID_TYPE_TICKER', 'classCode': 'TQBR', 'id': ticker})
    if data and data.get('instrument', {}).get('uid'):
        return data['instrument'], None
    found, err2 = call(s, 'FindInstrument', {'query': isin or ticker, 'instrumentKind': 'INSTRUMENT_TYPE_SHARE', 'apiTradeAvailableFlag': False})
    items = (found or {}).get('instruments', [])
    items = [i for i in items if i.get('ticker') == ticker or (isin and i.get('isin') == isin)]
    items.sort(key=lambda i: (i.get('classCode') != 'TQBR',))
    if items:
        return items[0], None
    return None, err or err2 or 'не найден'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--panel', type=Path, default=ROOT/'data/universe_panel_v1')
    p.add_argument('--raw', type=Path, default=ROOT/'data/moex_universe_raw')
    p.add_argument('--credentials', type=Path, default=ROOT/'private_access/connection.env')
    p.add_argument('--out', type=Path, default=ROOT/'data/tapi_dividends')
    a = p.parse_args()
    with np.load(a.panel/'panel.npz', allow_pickle=False) as z:
        tickers = list(z['tickers'])
    report = json.loads((a.panel/'report.json').read_text(encoding='utf8'))
    aliases = [x for v in report.get('aliases', {}).values() for x in v if '-' not in x]
    wanted = sorted(set(tickers+EXTRA+aliases))
    isins = {}
    for t in wanted:
        f = a.raw/'securities'/f'{t}.json'
        if f.exists():
            d = {r['name']: r['value'] for r in json.loads(f.read_text(encoding='utf8'))['description']}
            isins[t] = d.get('ISIN')
    s = session(a.credentials)
    a.out.mkdir(parents=True, exist_ok=True)
    ok = missing = 0; errors = {}
    for n, t in enumerate(wanted, 1):
        path = a.out/f'{t}.json'
        if path.exists():
            ok += 1; continue
        inst, err = instrument(s, t, isins.get(t))
        if inst is None:
            errors[t] = err; missing += 1; continue
        divs, err = call(s, 'GetDividends', {'instrumentId': inst['uid'], 'from': '2005-01-01T00:00:00Z',
                                             'to': date.today().isoformat()+'T23:59:59Z'})
        if divs is None:
            errors[t] = err; missing += 1; continue
        keep = {k: inst.get(k) for k in ('ticker', 'isin', 'uid', 'figi', 'classCode', 'lot', 'currency')}
        path.write_text(json.dumps(dict(instrument=keep, dividends=divs.get('dividends', [])), ensure_ascii=False), encoding='utf8')
        ok += 1
        if n % 20 == 0:
            print(f'  {n}/{len(wanted)}: получено {ok}, не найдено {missing}', flush=True)
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.out.glob('*.json')) if f.name != 'manifest.json'}
    (a.out/'manifest.json').write_text(json.dumps(dict(source=ENDPOINT+'GetDividends', requested=wanted, errors=errors,
        files=files, created=time.strftime('%Y-%m-%d %H:%M:%S'),
        note='Справочник брокера; отсутствие события не доказывает отсутствие выплаты'), ensure_ascii=False, indent=1), encoding='utf8')
    print(f'Готово: {ok} бумаг с ответом, {missing} не найдено (обычно давно исключённые). Папка: {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
