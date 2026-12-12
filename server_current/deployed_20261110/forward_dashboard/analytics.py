"""Portfolio valuation from the model ledger, with explicit missing quotes."""
from collections import defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def portfolios(events, quotes, daily, roles, capital=100000, now=None):
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(ZoneInfo('Europe/Moscow')).date().isoformat()
    accounts = {r: dict(cash=0., receivable=0., fees=0., capital=0., realized=0., holdings=defaultdict(lambda: [0., 0.])) for r in roles}
    last_trade={}
    for event in events:
        if event['kind']=='fill' and event['ticker'] and event['qty']:
            key=(event['role'],event['ticker'])
            if key not in last_trade or event['ts']>last_trade[key]:last_trade[key]=event['ts']
        a = accounts.setdefault(event['role'], dict(cash=0., receivable=0., fees=0., capital=0., realized=0., holdings=defaultdict(lambda: [0., 0.])))
        a['cash'] += event['cash']; a['receivable'] += event['receivable']; a['fees'] += event['fee']
        if event['kind'] == 'initial_capital':
            a['capital'] += event['cash']
        ticker, qty = event['ticker'], event['qty']
        if not ticker:
            continue
        held, cost = a['holdings'][ticker]
        if not qty:
            # Broker reconciliation can correct total fill value after the
            # quantity was already booked. These zero-quantity fills still
            # change cost basis (buy) or realized proceeds (sell).
            if event['kind']=='fill':
                cash_flow=event['cash']+event['fee']
                if cash_flow<0 and held>0:
                    a['holdings'][ticker]=[held,cost-cash_flow]
                else:
                    a['realized']+=cash_flow
            continue
        # Fill cash includes model commission/slippage; average price excludes
        # costs, which are shown separately and included in total equity P/L.
        gross = -(event['cash'] + event['fee']) if qty > 0 else event['cash'] + event['fee']
        if qty > 0:
            held += qty; cost += gross
        else:
            sold = -qty; average = cost / held if held else 0.
            a['realized'] += gross - sold * average
            held -= sold; cost -= sold * average
        if abs(held) < 1e-8:
            held, cost = 0., 0.
        a['holdings'][ticker] = [held, cost]
    result = []
    for role, a in accounts.items():
        positions, missing = [], []
        for ticker, (qty, cost) in sorted(a['holdings'].items()):
            if abs(qty) < 1e-8:
                continue
            quote = quotes.get(ticker, {})
            price, close = quote.get('price'), quote.get('previous_close')
            price = price if price is not None and price > 0 else None
            close = close if close is not None and close > 0 else None
            if price is None: missing.append(ticker)
            average = cost / qty
            value = qty * price if price is not None else None
            positions.append(dict(ticker=ticker, quantity=qty, average_price=average, price=price,
                quote_time=quote.get('time'), last_trade_time=last_trade.get((role,ticker)), previous_close=close, close_time=quote.get('close_time'),
                value=value, cost=cost, profit=value-cost if value is not None else None,
                profit_pct=price/average-1 if price is not None and average>0 else None,
                day_price_change=price-close if price is not None and close is not None else None,
                day_price_pct=price/close-1 if price is not None and close is not None else None,
                day_profit=qty*(price-close) if price is not None and close is not None else None))
        equity = a['cash']+a['receivable']+sum(p['value'] for p in positions) if not missing else None
        initial = a['capital'] or capital
        prev = [d for d in daily if d['role']==role and d['date']<today]
        previous = max(prev, key=lambda d: d['date']) if prev else None
        old_equity = previous['equity'] if previous else initial
        for p in positions:
            p['weight'] = p['value']/equity if p['value'] is not None and equity and equity>0 else None
        result.append(dict(role=role, cash=a['cash'], receivable=a['receivable'], fees=a['fees'],
            realized_profit=a['realized'], unrealized_profit=sum(p['profit'] for p in positions) if not missing else None,
            equity=equity, initial_capital=initial, total_profit=equity-initial if equity is not None else None,
            total_return=equity/initial-1 if equity is not None and initial else None,
            day_profit=equity-old_equity if equity is not None else None,
            day_return=equity/old_equity-1 if equity is not None and old_equity else None,
            day_base_date=previous['date'] if previous else None,
            instruments=len(positions), shares=sum(p['quantity'] for p in positions if p['ticker'] not in ('LQDT','TGLD@')),
            positions=positions, missing_prices=missing))
    return result
