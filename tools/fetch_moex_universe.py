"""Загрузка широкой истории акций Мосбиржи (ISS) для расширенной корзины.

Что скачивается (всё сохраняется «как есть», в исходном JSON ISS):
  1. Срезы рынка на первую торговую дату каждого месяца 2007..сегодня
     (по ним выбираются акции, которые хоть раз входили в топ по обороту,
     включая исключённые с биржи — это защищает от survivorship bias).
  2. Описание каждой бумаги (тип, ISIN, режимы торгов и даты истории).
  3. Дневная история по основным режимам торгов (T0 EQ** до 2013, T+ TQ** после).
  4. Дивиденды по данным ISS.
  5. Текущие параметры (лот) там, где бумага ещё торгуется.
  6. Справочник сплитов/консолидаций ISS.

Скрипт можно прерывать и запускать заново: готовые файлы не перекачиваются.
Сервер проекта и T-Invest не используются.

Запуск из корня проекта:
    .venv-review\\Scripts\\python.exe -m tools.fetch_moex_universe
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
ISS = 'https://iss.moex.com/iss'
MAIN_BOARDS = {'TQBR', 'TQBS', 'TQNE', 'TQNL', 'TQLV', 'TQDE', 'TQLI',
               'EQBR', 'EQBS', 'EQNE', 'EQNL', 'EQLV', 'EQDE', 'EQLI'}
# Список предыдущего пайплайна (115 бумаг) + крупные исторические названия.
# Окончательный состав определяется оборотом по срезам рынка, а не этим списком.
SEED = '''GAZP LKOH ROSN NVTK SNGS SNGSP TATN TATNP BANEP BANE SIBN RNFT SBER SBERP VTBR TCSG
CBOM BSPB SPBE RENI T GMKN NLMK CHMF MAGN ALRS PLZL POLY RUAL SELG VSMO MTLR MTLRP YNDX OZON
VKCO MAIL POSI HHRU CIAN ASTR DIAS IVAT YDEX HEAD MTSS RTKM RTKMP MGTS TTLK MGNT FIVE X5 LENT
LNTA MDMG DSKY OKEY IRAO HYDR FEES MSNG OGKB TGKA UPRO ENPG LSNG LSNGP DVEC AFLT NMTP FLOT GLTR
TRNFP PIKK LSRG SMLT ETLN PHOR AKRN KAZT KAZTP KZOS UGLD OZPH GEMC AGRO GCHE BELU ABRD AQUA NKHP
UWGN SVAV KMAZ UNAC AFKS MOEX RASP NKNC NKSH LIFE SOFL RGSS INGR PRFN LEAS SFIN TRMK OBUV ROLO
MSRS MRKV MRKU MRKP MRKS MRKC URKA MFON MVID DIXY QIWI SIBG RSTI MSTT GRAZ HMSG TRCN CHMK
NMTP POGR SGZH MTSI'''.split()

_local = threading.local()


def session():
    if not hasattr(_local, 's'):
        s = requests.Session()
        s.headers['User-Agent'] = 'vkr-research/1.0 (historical data, low rate)'
        _local.s = s
    return _local.s


def get(path, params, retries=6):
    url = f'{ISS}/{path}.json'
    params = {'iss.meta': 'off', **params}
    delay = 1.
    for attempt in range(retries):
        try:
            r = session().get(url, params=params, timeout=40)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f'ISS не ответил: {url} {params}: {exc}') from exc
            time.sleep(delay); delay = min(30., delay*2)


def block(payload, name):
    b = (payload or {}).get(name) or {}
    return [dict(zip(b.get('columns', []), row)) for row in b.get('data', [])]


def paged(path, params, name, page_hint=100):
    rows, start = [], 0
    while True:
        payload = get(path, {**params, 'start': start})
        part = block(payload, name)
        rows.extend(part)
        cursor = block(payload, name+'.cursor')
        if cursor:
            c = cursor[0]
            start = int(c['INDEX']) + int(c['PAGESIZE'])
            if start >= int(c['TOTAL']):
                break
        elif len(part) < page_hint:
            break
        else:
            start += len(part)
        if not part:
            break
        time.sleep(.05)
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sample_dates(start, end):
    index = ROOT/'data/imoex_history_20261027/IMOEX.csv'
    if index.exists():
        dates = pd.to_datetime(pd.read_csv(index).TRADEDATE)
    else:
        dates = pd.Series(pd.bdate_range(start, end))
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    first = dates.groupby(dates.dt.to_period('M')).min()
    # После последней даты индекса — первые рабочие дни месяцев.
    tail = pd.date_range(dates.max()+pd.Timedelta(days=1), end, freq='BMS') if len(dates) else []
    return sorted({d.date().isoformat() for d in list(first)+list(tail)})


def market_slice(out, day):
    path = out/'slices'/f'{day}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf8'))
    rows = paged('history/engines/stock/markets/shares/securities', {
        'date': day, 'iss.only': 'history,history.cursor',
        'history.columns': 'BOARDID,TRADEDATE,SECID,SHORTNAME,VALUE,CLOSE,NUMTRADES'}, 'history')
    rows = [r for r in rows if r.get('BOARDID') in MAIN_BOARDS]
    write_json(path, rows)
    return rows


def security(out, secid):
    path = out/'securities'/f'{secid}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf8'))
    payload = get(f'securities/{secid}', {'iss.only': 'description,boards'})
    value = dict(description=block(payload, 'description'), boards=block(payload, 'boards'))
    write_json(path, value)
    return value


def history(out, secid, board, start, end):
    path = out/'history'/f'{secid}__{board}.json'
    if path.exists():
        return
    rows = paged(f'history/engines/stock/markets/shares/boards/{board}/securities/{secid}', {
        'from': start, 'till': end, 'iss.only': 'history,history.cursor',
        'history.columns': 'BOARDID,TRADEDATE,SECID,SHORTNAME,NUMTRADES,VALUE,OPEN,LOW,HIGH,'
                           'LEGALCLOSEPRICE,WAPRICE,CLOSE,VOLUME'}, 'history')
    write_json(path, rows)


def dividends(out, secid):
    path = out/'dividends'/f'{secid}.json'
    if path.exists():
        return
    write_json(path, block(get(f'securities/{secid}/dividends', {}), 'dividends'))


def current(out, secid):
    path = out/'current'/f'{secid}.json'
    if path.exists():
        return
    payload = get(f'engines/stock/markets/shares/securities/{secid}', {'iss.only': 'securities'})
    write_json(path, block(payload, 'securities'))


def splits(out):
    path = out/'splits.json'
    if path.exists():
        return
    try:
        rows = paged('statistics/engines/stock/splits', {}, 'splits')
    except RuntimeError as exc:
        rows = {'error': str(exc)}
    write_json(path, rows)


def run_parallel(tasks, workers, label):
    done = failed = 0; errors = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, *args): args for fn, *args in tasks}
        for future in as_completed(futures):
            try:
                future.result(); done += 1
            except Exception as exc:  # noqa: BLE001 — показать все сбои, а не первый
                failed += 1; errors.append(f'{futures[future][1:]}: {exc}')
            if (done+failed) % 25 == 0 or done+failed == len(tasks):
                print(f'  {label}: {done+failed}/{len(tasks)}, ошибок {failed}', flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT/'data/moex_universe_raw')
    parser.add_argument('--start', default='2007-01-01')
    parser.add_argument('--end', default=date.today().isoformat())
    parser.add_argument('--top', type=int, default=60, help='Топ по обороту на каждом месячном срезе')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    print('Папка данных:', out, flush=True)

    days = sample_dates(args.start, args.end)
    print(f'1/5 Срезы рынка: {len(days)} месячных дат', flush=True)
    errors = run_parallel([(market_slice, out, d) for d in days], args.workers, 'срезы')
    ranked = {}
    for d in days:
        p = out/'slices'/f'{d}.json'
        if not p.exists():
            continue
        frame = pd.DataFrame(json.loads(p.read_text(encoding='utf8')))
        if frame.empty:
            continue
        value = frame.groupby('SECID').VALUE.sum().sort_values(ascending=False)
        for secid in value.index[:args.top]:
            ranked.setdefault(secid, d)
    candidates = sorted(set(ranked) | set(SEED))
    print(f'   Кандидатов: {len(candidates)} (из срезов {len(ranked)}, из списка {len(SEED)})', flush=True)

    print('2/5 Описания бумаг', flush=True)
    errors += run_parallel([(security, out, s) for s in candidates], args.workers, 'описания')

    jobs = []
    for secid in candidates:
        p = out/'securities'/f'{secid}.json'
        if not p.exists():
            continue
        info = json.loads(p.read_text(encoding='utf8'))
        for b in info['boards']:
            if b.get('boardid') not in MAIN_BOARDS or b.get('engine') != 'stock' or b.get('market') != 'shares':
                continue
            first, last = b.get('history_from'), b.get('history_till')
            if not first or not last or last < args.start or first > args.end:
                continue
            jobs.append((history, out, secid, b['boardid'], max(first, args.start), min(last, args.end)))
    print(f'3/5 История торгов: {len(jobs)} пар бумага/режим', flush=True)
    errors += run_parallel(jobs, args.workers, 'история')

    print('4/5 Дивиденды и текущие лоты', flush=True)
    errors += run_parallel([(dividends, out, s) for s in candidates] +
                           [(current, out, s) for s in candidates], args.workers, 'дивиденды/лоты')
    print('5/5 Сплиты', flush=True)
    splits(out)

    files = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob('*.json'))
             if p.name != 'manifest.json'}
    write_json(out/'manifest.json', dict(
        source=ISS, start=args.start, end=args.end, top_per_slice=args.top, main_boards=sorted(MAIN_BOARDS),
        candidates=candidates, first_top_date=ranked, seed=SEED, errors=errors, files=files,
        created=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time()-began),
        note='Сырые ответы ISS; цены не скорректированы, лоты на прошлые даты ISS не публикует.'))
    print(f'Готово за {(time.time()-began)/60:.1f} мин. Бумаг: {len(candidates)}, файлов: {len(files)}, '
          f'ошибок: {len(errors)}', flush=True)
    if errors:
        print('Первые ошибки:', *errors[:10], sep='\n  ')
        print('Запустите скрипт ещё раз: скачаются только недостающие файлы.')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
