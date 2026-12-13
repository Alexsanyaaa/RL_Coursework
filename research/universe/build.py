"""Сборка панели расширенной корзины из сырых ответов ISS Мосбиржи.

Правила (все решения попадают в report.json):
  * основной режим торгов дня — режим с наибольшим оборотом (T0 до 2013, T+ после);
  * сплиты/консолидации: цены до события делятся на коэффициент, история в
    единицах текущей акции; дивиденды до события пересчитываются так же;
  * переходы бумаг 1:1 (YNDX→YDEX, FIVE→X5, TCSG→T, MAIL→VKCO, HHRU→HEAD, ...)
    склеиваются только если цены по обе стороны разрыва согласуются; в разрыве
    бумага не торгуется, позиция оценивается по последней цене;
  * дивиденды ISS: дата отсечки → последний день покупки по режиму расчётов
    (T0 до 02.09.2013, T+2 до 30.07.2023, T+1 после); выплата — отсечка+30 дней;
    валютные дивиденды переводятся в рубли по курсу ЦБ на дату отсечки;
  * лот — текущий лот биржи (как и в прежней панели — сценарий современных лотов);
    если бумага уже не торгуется и лот неизвестен, это помечается в отчёте.
Цены не дорисовываются: до первой и после последней сделки бумага недоступна.
"""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from ..checksum import sha256
from ..io import atomic_json

ROOT = Path(__file__).resolve().parents[2]
SHARE_TYPES = {'common_share', 'preferred_share', 'depositary_receipt'}
SHARE_GROUPS = {'stock_shares', 'stock_dr'}
# Старый код -> новый код при обмене 1:1 (новый код наследует историю старого).
CHAINS = [('MTSI', 'MTSS'), ('MAIL', 'VKCO'), ('YNDX', 'YDEX'), ('FIVE', 'X5'), ('TCSG', 'T'),
          ('HHRU', 'HEAD'), ('CIAN', 'CNRU'), ('AGRO', 'RAGR'), ('SBER03', 'SBER'), ('SBERP03', 'SBERP')]
T_PLUS_2 = pd.Timestamp('2013-09-02')
T_PLUS_1 = pd.Timestamp('2023-07-31')
ROUND_FACTORS = np.array([2, 3, 4, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000], float)


# ---------------------------------------------------------------- загрузка

def _description(info):
    return {r.get('name'): r.get('value') for r in info.get('description', [])}


def load_iss(raw):
    """Коды с одним ISIN (SBER03→SBER, SBER-2007, допвыпуски -001D) — одна бумага:
    на каждую дату берётся строка с наибольшим оборотом среди всех её кодов и режимов."""
    raw = Path(raw)
    frames, meta, dividends = {}, {}, {}
    groups = {}
    for path in sorted((raw/'securities').glob('*.json')):
        secid = path.stem
        info = json.loads(path.read_text(encoding='utf8'))
        d = _description(info)
        kind, group = d.get('TYPE'), d.get('GROUP')
        if kind not in SHARE_TYPES and group not in SHARE_GROUPS:
            continue
        till = max([b.get('history_till') or '' for b in info.get('boards', [])] or [''])
        groups.setdefault(d.get('ISIN') or secid, []).append((secid, till, d, kind, group))
    for isin, members in groups.items():
        # Каноничный код: без суффикса допвыпуска, с самой поздней историей, короче.
        members.sort(key=lambda x: ('-' in x[0], x[1] == '' , tuple(-ord(c) for c in x[1]), len(x[0]), x[0]))
        secid, _, d, kind, group = members[0]
        parts = []
        for code, *_ in members:
            for h in sorted((raw/'history').glob(f'{code}__*.json')):
                rows = json.loads(h.read_text(encoding='utf8'))
                if rows:
                    parts.append(pd.DataFrame(rows))
        if not parts:
            continue
        lot, lot_source = None, 'unknown'
        cur = raw/'current'/f'{secid}.json'
        if cur.exists():
            rows = [r for r in json.loads(cur.read_text(encoding='utf8')) if r.get('LOTSIZE')]
            rows.sort(key=lambda r: (r.get('BOARDID') != 'TQBR', r.get('BOARDID', '')))
            if rows:
                lot, lot_source = float(rows[0]['LOTSIZE']), 'iss_current_'+str(rows[0].get('BOARDID'))
        frames[secid] = _primary(pd.concat(parts, ignore_index=True))
        meta[secid] = dict(type=kind, group=group, isin=d.get('ISIN'), name=d.get('SHORTNAME') or d.get('NAME'),
                           lot=lot, lot_source=lot_source, aliases=[c for c, *_ in members[1:]])
        dp = raw/'dividends'/f'{secid}.json'
        if dp.exists():
            dividends[secid] = [(r.get('registryclosedate'), r.get('value'), r.get('currencyid') or 'RUB')
                                for r in json.loads(dp.read_text(encoding='utf8'))]
    splits = []
    sp = raw/'splits.json'
    if sp.exists():
        rows = json.loads(sp.read_text(encoding='utf8'))
        if isinstance(rows, list):
            for r in rows:
                low = {k.lower(): v for k, v in r.items()}
                try:
                    splits.append((pd.Timestamp(low['tradedate']), low['secid'],
                                   float(low['after'])/float(low['before'])))
                except (KeyError, TypeError, ValueError, ZeroDivisionError):
                    continue
    return frames, meta, dividends, splits


def _primary(rows):
    """Один ряд на дату: режим с максимальным оборотом среди дней со сделками."""
    f = rows.rename(columns=str.upper).copy()
    for c in ('OPEN', 'CLOSE', 'VALUE', 'WAPRICE', 'LEGALCLOSEPRICE', 'NUMTRADES', 'VOLUME'):
        if c not in f:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors='coerce')
    close = f.CLOSE.where(f.CLOSE > 0, f.LEGALCLOSEPRICE.where(f.LEGALCLOSEPRICE > 0, f.WAPRICE))
    f['close'] = close
    f['open'] = f.OPEN.where(f.OPEN > 0, f.WAPRICE.where(f.WAPRICE > 0, close))
    f['value'] = f.VALUE.fillna(0.)
    f['date'] = pd.to_datetime(f.TRADEDATE)
    f = f[(f.close > 0) & (f.value > 0)]
    f = f.sort_values(['date', 'value']).groupby('date').tail(1)
    return f[['date', 'open', 'close', 'value', 'BOARDID']].rename(columns={'BOARDID': 'board'}).reset_index(drop=True)


def load_sqlite(path):
    """Локальная база прежнего пайплайна (только с 2014 г.) — для разработки/проверок."""
    con = sqlite3.connect(path)
    c = pd.read_sql('select ticker,date,open,close,value from candles_daily where value>0 and close>0', con)
    c['date'] = pd.to_datetime(c.date)
    frames = {t: g.drop(columns='ticker').assign(board='TQBR').sort_values('date').reset_index(drop=True)
              for t, g in c.groupby('ticker')}
    meta = {t: dict(type='common_share', group='stock_shares', isin=None, name=t, lot=None,
                    lot_source='unknown') for t in frames}
    return frames, meta, {}, []


def load_fx(path):
    f = pd.read_csv(path)
    f['source_date'] = pd.to_datetime(f.source_date)
    return {s: g.set_index('source_date').value.sort_index() for s, g in f.groupby('series')}


# ---------------------------------------------------------------- корректировки

def adjust_splits(frames, dividends, listed, report):
    """Сплиты/консолидации: цены до события делятся на коэффициент (новых акций за старую).

    Скачок цены > 3,5 раза без известного коэффициента тоже считается корпоративным
    событием (точный наблюдаемый коэффициент): за один день так меняется цена только
    при пересчёте числа акций, а фиктивная доходность испортила бы признаки и награду.
    Дивиденды пересчитываются позже, по правдоподобию доходности (см. dividend_events).
    """
    events = {}
    for secid, f in frames.items():
        if len(f) < 2:
            continue
        ratio = (f.close.shift(1)/f.open).to_numpy()
        ratio_c = (f.close.shift(1)/f.close).to_numpy()
        for k in range(1, len(f)):
            r = ratio_c[k] if np.isfinite(ratio_c[k]) else ratio[k]
            if not np.isfinite(r) or (1/3.5 < r < 3.5):
                continue
            day = f.date.iloc[k]
            known = [x for x in listed if x[1] == secid and abs((x[0]-day).days) <= 7]
            target = r if r >= 1 else 1/r
            nearest = ROUND_FACTORS[np.argmin(abs(np.log(ROUND_FACTORS/target)))]
            factor = nearest if r >= 1 else 1/nearest
            if known and abs(np.log(known[0][2]/r)) < np.log(1.3):
                factor, source = known[0][2], 'iss_splits'
            elif abs(np.log(nearest/target)) < np.log(1.15):
                source = 'price_jump_round_factor'
            else:
                factor, source = float(r), 'unexplained_jump_exact_ratio'
                report['unexplained_jumps'].append(dict(secid=secid, date=str(day.date()), ratio=float(r)))
            events.setdefault(secid, []).append((day, float(factor), source))
    for secid, items in events.items():
        f = frames[secid]
        for day, factor, source in items:
            f.loc[f.date < day, ['open', 'close']] /= factor
            report['splits'].append(dict(secid=secid, date=str(day.date()), new_per_old=factor, source=source))
    return events


def chain(frames, meta, dividends, report, splits=None):
    splits = {} if splits is None else splits
    for old, new in CHAINS:
        if old not in frames:
            continue
        if new not in frames:
            report['chains'].append(dict(old=old, new=new, status='successor_absent_kept_separate'))
            continue
        a, b = frames[old], frames[new]
        a = a[a.date < b.date.min()]
        if a.empty:
            report['chains'].append(dict(old=old, new=new, status='successor_history_already_covers'))
            del frames[old]; continue
        ratio = float(b.close.iloc[0]/a.close.iloc[-1])
        gap = int((b.date.min()-a.date.max()).days)
        if not 1/2.5 < ratio < 2.5:
            report['chains'].append(dict(old=old, new=new, status='rejected_price_mismatch', ratio=ratio))
            continue
        frames[new] = pd.concat([a, b], ignore_index=True)
        cut = b.date.min()
        dividends[new] = [d for d in dividends.get(old, []) if d[0] and pd.Timestamp(d[0]) < cut] + \
                         [d for d in dividends.get(new, []) if d[0] and pd.Timestamp(d[0]) >= a.date.max()]
        splits[new] = splits.get(old, [])+splits.get(new, [])
        meta[new]['predecessor'] = old
        del frames[old]; meta.pop(old, None); dividends.pop(old, None)
        report['chains'].append(dict(old=old, new=new, status='chained_1to1', last_old=str(a.date.max().date()),
                                     first_new=str(b.date.min().date()), gap_days=gap, price_ratio=ratio))


# ---------------------------------------------------------------- сборка

def issuer_groups(tickers):
    groups = {}
    for t in tickers:
        base = t[:-1] if t.endswith('P') and t[:-1] in tickers else t
        groups.setdefault(base, len(groups))
    return np.array([groups[t[:-1] if t.endswith('P') and t[:-1] in tickers else t] for t in tickers], np.int16)


def build(frames, meta, dividends, splits, fx, start, end, keep_top=80, liquidity_window=60, unknown_lot='one'):
    report = dict(splits=[], unexplained_jumps=[], chains=[], dropped=[], dividends=dict(converted=0, skipped=[]),
                  lots={}, delisted=[])
    split_events = adjust_splits(frames, dividends, splits, report)
    chain(frames, meta, dividends, report, split_events)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    counts = pd.concat([f.date for f in frames.values()]).value_counts()
    # Сессии выходного дня (с 2025 г.) не используются: малый оборот, исполнение в будни.
    dates = pd.DatetimeIndex(sorted(d for d, n in counts.items() if n >= 5 and start <= d <= end and d.weekday() < 5))
    tickers = sorted(frames)
    T, N = len(dates), len(tickers)
    pos = {d: i for i, d in enumerate(dates)}
    opens = np.full((T, N), np.nan); closes = np.full((T, N), np.nan); value = np.zeros((T, N))
    for j, t in enumerate(tickers):
        f = frames[t]
        f = f[f.date.isin(pos)]
        idx = f.date.map(pos).to_numpy()
        opens[idx, j] = f.open.to_numpy(); closes[idx, j] = f.close.to_numpy(); value[idx, j] = f.value.to_numpy()
    traded = np.isfinite(closes) & (value > 0)
    first = np.where(traded.any(0), traded.argmax(0), T)
    last = np.where(traded.any(0), T-1-traded[::-1].argmax(0), -1)
    listed = (np.arange(T)[:, None] >= first) & (np.arange(T)[:, None] <= last)
    filled = pd.DataFrame(closes).ffill().to_numpy()
    # Причинная ликвидность: медиана оборота за окно до даты включительно (дни без сделок = 0).
    liquidity = pd.DataFrame(np.where(listed, value, np.nan)).fillna(0.).rolling(liquidity_window, min_periods=1).median().to_numpy()
    liquidity = np.where(listed, liquidity, 0.)
    rank = (-liquidity).argsort(1).argsort(1)
    ever_top = ((rank < keep_top) & (liquidity > 0)).any(0)
    keep = np.flatnonzero(ever_top)
    for j in np.flatnonzero(~ever_top):
        report['dropped'].append(dict(secid=tickers[j], reason=f'never in top{keep_top} by {liquidity_window}d median turnover'))
    tickers = [tickers[j] for j in keep]
    opens, closes, value, traded, listed, filled, liquidity = (a[:, keep] for a in (opens, closes, value, traded, listed, filled, liquidity))
    first, last = first[keep], last[keep]
    N = len(tickers)
    lots = np.ones(N); lot_known = np.zeros(N, bool)
    for j, t in enumerate(tickers):
        lot = meta.get(t, {}).get('lot')
        if lot and np.isfinite(lot) and lot > 0:
            lots[j], lot_known[j] = lot, True
            report['lots'][t] = dict(lot=lot, source=meta[t]['lot_source'])
        else:
            report['lots'][t] = dict(lot=1. if unknown_lot == 'one' else None, source='unknown_assumed_1' if unknown_lot == 'one' else 'unknown_excluded')
    report['aliases'] = {t: meta[t]['aliases'] for t in tickers if meta.get(t, {}).get('aliases')}
    report['names'] = {t: meta.get(t, {}).get('name') for t in tickers}
    delisted = last < T-10
    for j in np.flatnonzero(delisted):
        report['delisted'].append(dict(secid=tickers[j], last_trade=str(dates[last[j]].date())))
    # Цена для оценки: последняя известная; до первой сделки — первая цена (бумага недоступна).
    price = pd.DataFrame(filled).bfill().to_numpy()
    open_px = np.where(traded & np.isfinite(opens), opens, price)
    events = dividend_events(tickers, dividends, dates, fx, report, split_events, price)
    issuer = issuer_groups(tickers)
    return dict(dates=dates.values.astype('datetime64[D]'), tickers=np.array(tickers), opens=open_px, closes=price,
                value=value, traded=traded, listed=listed, liquidity=liquidity, first=first, last=last,
                delisted=delisted, lots=lots, lot_known=lot_known, issuer=issuer), events, report


def dividend_events(tickers, dividends, dates, fx, report, split_events=None, price=None):
    """Строки дивидендов: (отсечка, сумма, валюта[, последний день покупки, дата выплаты])."""
    col = {t: j for j, t in enumerate(tickers)}
    split_events = split_events or {}
    out = []
    darr = dates.values
    report['dividends'].setdefault('split_rescaled', [])
    for t, rows in dividends.items():
        if t not in col:
            continue
        for row in rows:
            registry, amount, currency = row[:3]
            last_buy_date = row[3] if len(row) > 3 else None
            payment = row[4] if len(row) > 4 else None
            if registry is None or amount is None or not np.isfinite(float(amount)) or float(amount) <= 0:
                continue
            reg = pd.Timestamp(registry)
            if last_buy_date:
                lb = int(np.searchsorted(darr, pd.Timestamp(last_buy_date).to_datetime64(), side='right'))-1
            else:
                r = int(np.searchsorted(darr, reg.to_datetime64(), side='right'))-1
                lb = r-(0 if reg < T_PLUS_2 else 2 if reg < T_PLUS_1 else 1)
            if lb < 0 or lb >= len(dates)-1:
                continue
            amount = float(amount)
            cur = str(currency).upper()
            if cur not in ('RUB', 'SUR', 'RUR'):
                series = {'USD': 'usd_rub', 'EUR': 'eur_rub'}.get(cur)
                if series is None or series not in fx:
                    report['dividends']['skipped'].append(dict(secid=t, registry=str(reg.date()), currency=cur))
                    continue
                rate = fx[series][:reg]
                if rate.empty:
                    continue
                amount *= float(rate.iloc[-1]); report['dividends']['converted'] += 1
            # Сплит после отсечки: источник мог дать сумму на старую акцию. Выбираем вариант
            # с правдоподобной доходностью к цене (цены уже в единицах текущей акции).
            factor = float(np.prod([f for d, f, _ in split_events.get(t, []) if d > reg])) if split_events.get(t) else 1.
            if factor != 1. and price is not None and np.isfinite(price[lb, col[t]]):
                y_raw, y_adj = amount/price[lb, col[t]], amount/factor/price[lb, col[t]]
                if abs(np.log(max(y_adj, 1e-9)/.06)) < abs(np.log(max(y_raw, 1e-9)/.06)):
                    report['dividends']['split_rescaled'].append(dict(secid=t, registry=str(reg.date()), factor=factor,
                                                                      raw_yield=y_raw, used_yield=y_adj))
                    amount /= factor
            pay = pd.Timestamp(payment) if payment else reg+pd.Timedelta(days=30)
            if pay <= reg or pay > reg+pd.Timedelta(days=200):
                pay = reg+pd.Timedelta(days=30)
            if price is not None and np.isfinite(price[lb, col[t]]) and amount/price[lb, col[t]] > .5:
                report['dividends']['skipped'].append(dict(secid=t, registry=str(reg.date()), reason='yield>50%'))
                continue
            out.append((lb+1, col[t], amount, pay.date().isoformat(), str(reg.date())))
    out.sort()
    unique, seen = [], set()
    for e in out:
        key = (e[1], e[4], round(e[2], 6))
        if key not in seen:
            seen.add(key); unique.append(e)
    report['dividends']['events'] = len(unique)
    report['dividends']['stocks_with_dividends'] = len({e[1] for e in unique})
    return unique


def load_tapi_dividends(folder):
    """Справочник брокера: {тикер: [(отсечка, сумма, валюта, последний день покупки, выплата)]}."""
    out = {}
    for f in sorted(Path(folder).glob('*.json')):
        if f.name == 'manifest.json':
            continue
        data = json.loads(f.read_text(encoding='utf8'))
        rows = []
        for d in data.get('dividends', []):
            net = d.get('dividendNet') or {}
            amount = float(net.get('units', 0) or 0)+float(net.get('nano', 0) or 0)/1e9
            if amount <= 0 or not d.get('recordDate'):
                continue
            rows.append((d['recordDate'][:10], amount, (net.get('currency') or 'rub').upper(),
                         (d.get('lastBuyDate') or '')[:10] or None, (d.get('paymentDate') or '')[:10] or None))
        out[f.stem] = rows
    return out


def save(out, arrays, events, report, sources):
    out = Path(out)
    if out.exists() and not (out/'manifest.json').exists():
        import shutil; shutil.rmtree(out)  # недособранная панель от прерванного запуска
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'panel.npz', **arrays)
    atomic_json(out/'dividends.json', [dict(ex_index=int(a), col=int(b), amount=float(c), pay=d, registry=e)
                                       for a, b, c, d, e in events])
    atomic_json(out/'report.json', report)
    files = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
    atomic_json(out/'manifest.json', dict(files=files, sources=sources, tickers=list(arrays['tickers']),
        first=str(arrays['dates'][0]), last=str(arrays['dates'][-1]),
        assumptions=['Текущие лоты применены ко всей истории (как в прежней панели)',
                     'Дивиденды — справочник ISS; выплата через 30 дней после отсечки, до налогов',
                     'Бумага доступна только в дни фактических сделок; в разрывах цена не дорисовывается']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', type=Path, default=ROOT/'data/moex_universe_raw')
    p.add_argument('--sqlite', type=Path, help='Вместо ISS: база прежнего пайплайна (с 2014 г.)')
    p.add_argument('--fx', type=Path, default=ROOT/'data/macro_snapshot_20261027/levels.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start', default='2007-01-01'); p.add_argument('--end', default='2100-01-01')
    p.add_argument('--keep-top', type=int, default=80)
    p.add_argument('--dividends', type=Path, default=ROOT/'data/tapi_dividends',
                   help='Дивиденды T-Invest API (tools.fetch_tapi_dividends); ISS их больше не отдаёт')
    p.add_argument('--unknown-lot', choices=['one', 'exclude'], default='one')
    a = p.parse_args()
    if a.sqlite:
        frames, meta, divs, splits = load_sqlite(a.sqlite); src = dict(sqlite=str(a.sqlite), sqlite_sha256=sha256(a.sqlite))
    else:
        frames, meta, divs, splits = load_iss(a.raw)
        src = dict(raw=str(a.raw), raw_manifest_sha256=sha256(a.raw/'manifest.json'))
    if a.dividends and a.dividends.exists():
        tapi = load_tapi_dividends(a.dividends)
        divs = {k: v for k, v in divs.items() if v}
        divs.update(tapi)
        src['dividends'] = str(a.dividends)
        src['dividends_manifest_sha256'] = sha256(a.dividends/'manifest.json') if (a.dividends/'manifest.json').exists() else None
    else:
        print('ВНИМАНИЕ: нет папки дивидендов', a.dividends, '— панель будет без дивидендов')
    fx = load_fx(a.fx)
    arrays, events, report = build(frames, meta, divs, splits, fx, a.start, a.end, a.keep_top, unknown_lot=a.unknown_lot)
    save(a.out, arrays, events, report, src)
    print(f'Панель: {len(arrays["dates"])} сессий {arrays["dates"][0]}..{arrays["dates"][-1]}, бумаг {len(arrays["tickers"])}, '
          f'дивидендов {len(events)}, сплитов {len(report["splits"])}, склеек {sum(c["status"]=="chained_1to1" for c in report["chains"])}, '
          f'необъяснённых скачков {len(report["unexplained_jumps"])}, исключено с биржи {len(report["delisted"])}')


if __name__ == '__main__':
    main()
