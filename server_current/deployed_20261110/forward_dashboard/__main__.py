import argparse
import json
import os
import socket
import threading
import time
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from forward_dashboard.analytics import portfolios
from forward_dashboard.imoex import for_portfolios
from forward_dashboard import benchmarks


COST = .001  # model commission 0.05% + slippage 0.05%, as in the journal


def trade_results(rows):
    """Per filled order: amount; for a sale, net profit against the average purchase cost, both including model costs."""
    book, out = {}, {}
    for oid, role, ticker, direction, lot, filled, gross in rows:
        shares = filled * lot; key = (role, ticker); qty, cost = book.get(key, (0., 0.))
        if direction == 'BUY':
            book[key] = (qty + shares, cost + gross * (1 + COST)); out[oid] = dict(amount=gross)
        else:
            basis = cost * min(shares, qty) / qty if qty > 0 else None
            net = gross * (1 - COST)
            out[oid] = dict(amount=gross, profit=None if basis is None else net - basis,
                            profit_pct=None if not basis else net / basis - 1)
            if qty > 0: book[key] = (max(qty - shares, 0.), cost - (basis or 0.))
    return out


def snapshot(folder, market_file=None):
    result = {'status': {}, 'daily': [], 'positions': [], 'orders': []}
    market = {'quotes': {}, 'updated_at': None, 'error': 'Котировки ещё не получены'}
    if market_file:
        try: market = json.loads(market_file.read_text(encoding='utf-8'))
        except (OSError,ValueError): pass
    try:  # a run may publish its own quotes for tickers the market monitor does not cover
        own = json.loads((folder / 'quotes.json').read_text(encoding='utf-8')).get('quotes', {})
        market = dict(market, quotes={**own, **(market.get('quotes') or {})})
    except (OSError, ValueError):
        pass
    result['market'] = {k: market.get(k) for k in ('updated_at','error')}
    result['_quotes'] = market.get('quotes') or {}
    result['portfolios'] = []
    try:
        status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
        result['status'] = {key: status.get(key) for key in ('status', 'updated_at', 'error', 'trial', 'comparison')}
    except (OSError, ValueError):
        result['status'] = {'status': 'unavailable', 'error': 'Состояние пока недоступно'}
    database = folder / 'journal.sqlite'
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True, timeout=3)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            queries = {
                'daily': 'SELECT role,date,equity,cash,receivable FROM daily ORDER BY date,role',
                'positions': 'SELECT role,ticker,SUM(qty) AS quantity FROM events WHERE ticker IS NOT NULL GROUP BY role,ticker HAVING ABS(SUM(qty))>0.000001 ORDER BY role,ticker',
                'orders': 'SELECT id,role,ticker,direction,lots,lot,created,status,filled,gross,broker_fee FROM orders ORDER BY created DESC LIMIT 300',
            }
            for key, query in queries.items():
                result[key] = [dict(row) for row in db.execute(query)]
            pnl = trade_results(db.execute('SELECT id,role,ticker,direction,lot,filled,gross FROM orders WHERE filled>0 ORDER BY created'))
            for order in result['orders']:
                order.update(pnl.get(order.pop('id'), {}))
            events = [dict(row) for row in db.execute('SELECT role,ts,kind,ticker,qty,cash,receivable,fee FROM events ORDER BY ts,rowid')]
            config_row = db.execute("SELECT value FROM kv WHERE key='config'").fetchone()
            config = json.loads(config_row[0]) if config_row else {}
            reset_row = db.execute("SELECT value FROM kv WHERE key='daily_reset_requested'").fetchone()
            result['daily_reset_completed'] = bool(reset_row and json.loads(reset_row[0]).get('status') == 'completed')
            result['index_resets'] = {}
            for row in db.execute("SELECT key,value FROM kv WHERE key LIKE 'index_reset:%'"):
                role=row[0].split(':',1)[1]; reset=json.loads(row[1])
                first=db.execute('SELECT MIN(created) FROM orders WHERE role=? AND filled>0 AND gross>0 AND created>=?',(role,reset['reset_at'])).fetchone()[0]
                result['index_resets'][role]=dict(reset,first_trade_at=first)
            result['index_anchors'] = {row[0].split(':',1)[1]:json.loads(row[1]) for row in db.execute("SELECT key,value FROM kv WHERE key LIKE 'index_start_signal:%'")}
            result['portfolios'] = portfolios(events, market.get('quotes',{}), result['daily'],config.get('roles',[]),config.get('capital',100000))
    result['imoex'] = for_portfolios(result['daily'],result['portfolios'],result.get('index_anchors',{}),result.get('daily_reset_completed',False),result.get('index_resets',{}))
    return result


def merged(folders, market_file=None):
    """Primary run plus extra runs (separate journals) shown as one page; read-only."""
    result = snapshot(folders[0], market_file)
    for folder in folders[1:]:
        extra = snapshot(folder, market_file)
        for key in ('daily', 'positions', 'orders', 'portfolios'):
            result[key] = result.get(key, []) + extra.get(key, [])
        result['orders'].sort(key=lambda r: r.get('created', ''), reverse=True)
        result['_quotes'] = {**extra.get('_quotes', {}), **result.get('_quotes', {})}
        result['status']['comparison'] = (result['status'].get('comparison') or []) + (extra['status'].get('comparison') or [])
        if extra['status'].get('error') and not result['status'].get('error'):
            result['status']['error'] = folder.name + ': ' + str(extra['status']['error'])
        a, b = result.get('imoex', {}), extra.get('imoex', {})
        if b.get('available'):
            if not a.get('available'):
                result['imoex'] = b
            else:
                for key in ('by_role', 'unavailable_by_role', 'chart_by_role'):
                    a.setdefault(key, {}).update(b.get(key, {}))
    return result


def with_virtual(result):
    path=Path('/run/vkr-dashboard-paper/portfolios.json')
    try:
        extra=json.loads(path.read_text())
        roles={'paper64_'+a for a in ('sac','ppo','td3')}
        if {p['role'] for p in extra['portfolios']}!=roles or {p['strategy'] for p in extra['comparison']}!=roles:
            raise ValueError('Missing model')
        json.dumps(extra,allow_nan=False)
        days=extra['daily']
        if not days or any(x['role'] not in roles for x in days):
            raise ValueError('Invalid days')
        result['portfolios'].extend(extra['portfolios'])
        result['daily'].extend(days)
        result['status']['comparison']=(result['status'].get('comparison') or [])+extra['comparison']
    except (OSError,ValueError,TypeError,KeyError):
        result['paper_warning']='Расчёт портфелей из 64 сетей недоступен'
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--market', type=Path)
    parser.add_argument('--prices', type=Path, help='daily panel folder for virtual buy-and-hold and rule-based comparisons')
    parser.add_argument('--extra-state', type=Path, action='append', default=[], help='another run journal shown on the same page')
    args = parser.parse_args()
    page = Path(__file__).with_name('index.html').read_bytes()

    last_request = [time.monotonic()]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            last_request[0] = time.monotonic()
            if self.path == '/':
                payload, mime, code = page, 'text/html; charset=utf-8', 200
            elif self.path == '/api/snapshot':
                try:
                    payload = json.dumps(with_virtual((lambda r: benchmarks.add(r, args.prices, r.pop('_quotes', {})) if args.prices else (r.pop('_quotes', None), r)[1])(merged([args.state, *args.extra_state],args.market))), ensure_ascii=False, allow_nan=False).encode('utf-8')
                    code = 200
                except (OSError, sqlite3.Error, ValueError):
                    payload = json.dumps({'error': 'Не удалось прочитать журнал; повтор через 15 секунд'}, ensure_ascii=False).encode('utf-8')
                    code = 503
                mime = 'application/json; charset=utf-8'
            else:
                payload, mime, code = b'Not found', 'text/plain', 404
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    # systemd socket activation (vkr-dashboard.socket): the page starts on the first request and,
    # with VKR_DASHBOARD_IDLE seconds without requests, exits; the socket keeps listening.
    if os.environ.get('LISTEN_PID') == str(os.getpid()) and int(os.environ.get('LISTEN_FDS', '0')) >= 1:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler, bind_and_activate=False)
        server.socket.close()
        server.socket = socket.socket(fileno=3)
        print('Dashboard started by systemd socket 127.0.0.1:%d' % args.port, flush=True)
    else:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
        print(f'Dashboard listening on 127.0.0.1:{args.port}', flush=True)
    idle = int(os.environ.get('VKR_DASHBOARD_IDLE', '0'))
    if idle > 0:
        def stop_when_idle():
            while time.monotonic() - last_request[0] < idle:
                time.sleep(15)
            print(f'No requests for {idle} s; exiting until the next request', flush=True)
            server.shutdown()
        threading.Thread(target=stop_when_idle, daemon=True).start()
    server.serve_forever()


if __name__ == '__main__':
    main()
