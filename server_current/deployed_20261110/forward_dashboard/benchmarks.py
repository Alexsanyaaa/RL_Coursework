"""Virtual comparisons on daily closes, no broker orders (read-only).

- buy_hold_for: per agent, equal-value fractional purchase of the agent's universe at the close of its start
  day, then held; 0.05% commission + 0.05% slippage on the purchase; cash dividends added on ex-date.
- momentum: rule-based top-6 by 12-1 month momentum (close 21 sessions ago / close 252 sessions ago) among
  the eligible 31 stocks, equal weights, 40% issuer cap, every 21 sessions, trade at the next open with the
  same costs, leftover in LQDT.  Started on the signal day of the concentrated agents.
Prices: the daily panel of the concentrated run (/var/lib/vkr-conc31/forward/feed).
"""
import json
from pathlib import Path
import numpy as np

COST = .001
LEGACY = 12
ISSUER = {'SBERP': 'SBER', 'TATNP': 'TATN', 'RTKMP': 'RTKM', 'SNGSP': 'SNGS'}
RULE = 'rule_momentum'


def load(folder):
    folder = Path(folder)
    with np.load(folder / 'panel.npz', allow_pickle=False) as z:
        p = {k: z[k] for k in ('dates', 'tickers', 'opens', 'closes', 'eligible', 'daily_lots')}
    div = {}
    for i, rows in json.loads((folder / 'dividends.json').read_text(encoding='utf-8'))['panel'].items():
        for j, amount, _ in rows: div.setdefault(int(i), []).append((int(j), float(amount)))
    p['dividends'] = div; p['dates'] = [str(d) for d in p['dates']]; p['tickers'] = [str(t) for t in p['tickers']]
    return p


def _buy(p, i, ids, capital, prices):
    units = np.zeros(len(p['tickers'])); cash = capital; each = capital / max(len(ids), 1)
    for j in ids:
        lot = float(p['daily_lots'][i, j]); n = np.floor(each / (prices[j] * (1 + COST)) / lot) * lot
        units[j] = n; cash -= n * prices[j] * (1 + COST)
    return units, cash


def _value(p, i, units, cash):
    return cash + float(units @ p['closes'][i])


def buy_hold_for(p, start, conc, capital=100000.):
    dates = p['dates']
    if start not in dates: return None
    i0 = dates.index(start); n = len(p['tickers']) - 1
    cols = range(n) if conc else range(LEGACY)
    ids = [j for j in cols if p['eligible'][i0, j]]
    if not ids: return None
    prices = p['closes'][i0, ids]
    if not np.all(np.isfinite(prices) & (prices > 0)): return None
    # Only the passive virtual benchmark allows fractional shares.
    units = np.zeros(len(p['tickers']))
    units[ids] = (capital / (1 + COST) / len(ids)) / prices
    cash = 0.
    series = []; received = {}
    for i in range(i0, len(dates)):
        if i > i0:
            for j, a in p['dividends'].get(i, []):
                cash += units[j] * a; received[j] = received.get(j, 0.) + units[j] * a
        series.append(dict(role='buyhold', date=dates[i], equity=_value(p, i, units, cash)))
    skipped = [p['tickers'][j] for j in ids if units[j] == 0]
    return dict(series=series, stocks=len(ids), skipped=skipped, base_date=start, current_date=dates[-1], _units=units, _cash=cash, _i0=i0, _received=received,
                bh_return=series[-1]['equity'] / capital - 1, bh_equity=series[-1]['equity'])


def _momentum_targets(p, i):
    n = len(p['tickers']) - 1
    if i < 252: return []
    score = {}
    for j in range(n):
        if p['eligible'][i, j] and p['eligible'][i - 21, j] and p['eligible'][i - 252, j]:
            score[j] = p['closes'][i - 21, j] / p['closes'][i - 252, j] - 1
    return sorted(score, key=lambda j: -score[j])[:6]


def momentum(p, start, capital=100000.):
    dates = p['dates']
    if start not in dates: return None
    i0 = dates.index(start); fund = len(p['tickers']) - 1
    units = np.zeros(len(p['tickers'])); cash = capital; rows = []; cost = {}; fees = 0.; last_signal = None; trades = []
    for i in range(i0, len(dates)):
        signal = i - 1
        if signal >= i0 and (last_signal is None or signal - last_signal >= 21):
            ids = _momentum_targets(p, signal); last_signal = signal
            prices = p['opens'][i]; equity = cash + float(units @ prices)
            for j in np.flatnonzero(units):  # sell everything not kept (and the fund)
                cash += units[j] * prices[j] * (1 - COST); fees += units[j] * prices[j] * COST; units[j] = 0.; cost.pop(j, None)
            new, left = _buy(p, i, ids, cash - 1000, prices); fees += float(new @ prices) * COST
            cash = left + 1000; units = new
            for j in ids: cost[j] = float(new[j] * prices[j] * (1 + COST))
            lot = float(p['daily_lots'][i, fund]); k = np.floor(max(cash - 1000, 0) / (prices[fund] * 1.001) / lot) * lot
            units[fund] += k; cash -= k * prices[fund] * 1.001; cost[fund] = cost.get(fund, 0.) + k * prices[fund] * 1.001
            trades.append(dict(date=dates[i], tickers=[p['tickers'][j] for j in ids]))
        if i > i0: cash += sum(units[j] * a for j, a in p['dividends'].get(i, []))
        rows.append(dict(role=RULE, date=dates[i], equity=_value(p, i, units, cash), cash=cash, receivable=0.))
    i = len(dates) - 1; equity = rows[-1]['equity']; positions = []
    for j in np.flatnonzero(units):
        price = float(p['closes'][i, j]); value = units[j] * price; c = cost.get(j, value)
        positions.append(dict(ticker=p['tickers'][j], quantity=float(units[j]), average_price=c / units[j], price=price, value=value, cost=c,
                              profit=value - c, profit_pct=value / c - 1 if c else None, weight=value / equity, last_trade_time=trades[-1]['date'] if trades else None,
                              day_price_change=price - float(p['closes'][i - 1, j]), day_price_pct=price / float(p['closes'][i - 1, j]) - 1))
    prev = rows[-2]['equity'] if len(rows) > 1 else capital
    portfolio = dict(role=RULE, cash=cash, receivable=0., fees=fees, realized_profit=None, unrealized_profit=sum(x['profit'] for x in positions),
                     equity=equity, initial_capital=capital, total_profit=equity - capital, total_return=equity / capital - 1,
                     day_profit=equity - prev, day_return=equity / prev - 1, day_base_date=rows[-2]['date'] if len(rows) > 1 else None,
                     instruments=len(positions), shares=sum(x['quantity'] for x in positions if x['ticker'] != 'LQDT'), positions=positions, missing_prices=[],
                     virtual=True, trades=trades)
    eq = np.array([r['equity'] for r in rows]); ret = np.diff(np.log(eq))
    comparison = dict(strategy=RULE, asof=dates[-1], sessions=len(rows) - 1, equity=equity, total_return=equity / capital - 1,
                      max_drawdown=float((1 - eq / np.maximum.accumulate(eq)).max()), excess_sharpe=None, statistics='preliminary')
    return rows, portfolio, comparison


def holding_portfolio(p, b, role, quotes, capital=100000.):
    """The virtual buy-and-hold as a portfolio card: per stock purchase, current value, profit and dividends."""
    i0, last = b['_i0'], len(p['dates']) - 1; units = b['_units']; positions = []
    for j in np.flatnonzero(units):
        t = p['tickers'][j]; q = (quotes.get(t) or {}).get('price'); close = float(p['closes'][last, j])
        price = float(q) if q else close; prev = close if q else float(p['closes'][last - 1, j])
        buy = float(p['closes'][i0, j]); n = float(units[j]); div = b['_received'].get(j, 0.)
        positions.append(dict(ticker=t, quantity=n, average_price=buy, price=price, value=n * price, cost=n * buy,
                              profit=n * (price - buy), profit_pct=price / buy - 1, dividends=div,
                              day_price_change=price - prev, day_price_pct=price / prev - 1, last_trade_time=None))
    stock = sum(x['value'] for x in positions); equity = b['_cash'] + stock
    for x in positions: x['weight'] = x['value'] / equity
    positions.sort(key=lambda x: -x['value'])
    closes = [r['equity'] for r in b['series']]; prev = closes[-1] if any((quotes.get(x['ticker']) or {}).get('price') for x in positions) else (closes[-2] if len(closes) > 1 else capital)
    dividends = sum(b['_received'].values()); fees = sum(x['cost'] for x in positions) * COST
    portfolio = dict(role=role, cash=b['_cash'], receivable=0., fees=fees, realized_profit=None, unrealized_profit=sum(x['profit'] for x in positions),
                     equity=equity, initial_capital=capital, total_profit=equity - capital, total_return=equity / capital - 1,
                     day_profit=equity - prev, day_return=equity / prev - 1, day_base_date=b['current_date'],
                     instruments=len(positions), shares=sum(x['quantity'] for x in positions), positions=positions, missing_prices=[],
                     virtual=True, dividends_received=dividends, base_date=b['base_date'], stocks=b['stocks'], skipped=b['skipped'])
    eq = np.array(closes); comparison = dict(strategy=role, asof=b['current_date'], sessions=len(closes) - 1, equity=float(eq[-1]),
                                             total_return=float(eq[-1] / capital - 1), max_drawdown=float((1 - eq / np.maximum.accumulate(eq)).max()),
                                             excess_sharpe=None, statistics='preliminary')
    return portfolio, comparison


def current_value(p, b, quotes):
    """Buy-and-hold value at the latest quotes; None if a held stock has no quote."""
    value = b['_cash']
    for j in np.flatnonzero(b['_units']):
        price = (quotes.get(p['tickers'][j]) or {}).get('price')
        if not price: return None
        value += b['_units'][j] * float(price)
    return value


def add(result, prices_folder, quotes=None, rule_start='2026-11-05'):
    """Hide the buy-and-hold bot, add a per-agent virtual buy-and-hold comparison and the rule-based portfolio."""
    for key in ('daily', 'positions', 'orders', 'portfolios'):
        result[key] = [r for r in result.get(key, []) if r.get('role') != 'buy_hold']
    result['status']['comparison'] = [r for r in (result['status'].get('comparison') or []) if r.get('strategy') != 'buy_hold']
    try:
        p = load(prices_folder)
    except (OSError, ValueError, KeyError) as exc:
        result['buyhold'] = {'available': False, 'warning': 'Нет дневных цен для сравнения: ' + type(exc).__name__}; return result
    sim = momentum(p, rule_start)
    if sim:
        rows, portfolio, comparison = sim
        result['daily'] += rows; result['portfolios'].append(portfolio); result['status']['comparison'].append(comparison)
    first = {}
    for r in result['daily']:
        if r['role'] not in first or r['date'] < first[r['role']]: first[r['role']] = r['date']
    first.update(result.get('index_anchors') or {})
    first.update({role: reset['reset_at'][:10] for role, reset in (result.get('index_resets') or {}).items()})
    by_role, chart_by_role, unavailable = {}, {}, {}
    for port in result['portfolios']:
        role = port['role']; start = first.get(role)
        b = buy_hold_for(p, start, role.startswith('conc_') or role == RULE) if start else None
        if not b: unavailable[role] = 'Сравнение появится после первого закрытия дня.'; continue
        tr = port.get('total_return')
        if not port.get('virtual'):  # the agent is valued at current quotes, so the benchmark must be too
            value = current_value(p, b, quotes or {})
            if value is not None:
                b = dict(b, bh_equity=value, bh_return=value / 100000. - 1, at_quotes=True)
        by_role[role] = dict(b, strategy_return=tr, difference=None if tr is None else tr - b['bh_return'])
        chart_by_role[role] = b.pop('series'); by_role[role].pop('series', None); [by_role[role].pop(k, None) for k in ('_units', '_cash', '_i0', '_received')]
    lines, current = [], {}
    for role, start, conc in (('bh12', '2026-10-28', False), ('bh31', '2026-11-05', True)):
        b = buy_hold_for(p, start, conc)
        if b:
            lines += [dict(r, role=role) for r in b['series']]
            value = current_value(p, b, quotes or {})
            if value is not None: current[role] = value
            portfolio, comparison = holding_portfolio(p, b, role, quotes or {})
            result['portfolios'].append(portfolio); result['status']['comparison'].append(comparison)
    result['buyhold'] = dict(available=True, by_role=by_role, chart_by_role=chart_by_role, unavailable_by_role=unavailable, lines=lines, current=current)
    return result
