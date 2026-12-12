import json
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

from trading_env.tariffs import trade_commission_rub
from live.api import value


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, folder):
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder/'journal.sqlite', timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
        PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, role TEXT NOT NULL, ts TEXT NOT NULL,
          kind TEXT NOT NULL,ticker TEXT,qty REAL NOT NULL DEFAULT 0,cash REAL NOT NULL DEFAULT 0,
          receivable REAL NOT NULL DEFAULT 0,fee REAL NOT NULL DEFAULT 0,meta TEXT NOT NULL DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY,role TEXT NOT NULL,ticker TEXT NOT NULL,
          direction TEXT NOT NULL,lots INTEGER NOT NULL,lot INTEGER NOT NULL,created TEXT NOT NULL,
          status TEXT NOT NULL,filled INTEGER NOT NULL DEFAULT 0,gross REAL NOT NULL DEFAULT 0,
          broker_fee REAL NOT NULL DEFAULT 0,response TEXT NOT NULL DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY,role TEXT NOT NULL,signal_date TEXT NOT NULL,
          created TEXT NOT NULL,weights TEXT,target TEXT,status TEXT NOT NULL,observation_sha256 TEXT);
        CREATE TABLE IF NOT EXISTS daily(role TEXT NOT NULL,date TEXT NOT NULL,equity REAL NOT NULL,
          cash REAL NOT NULL,receivable REAL NOT NULL,stock_orders INTEGER NOT NULL,rf REAL NOT NULL,
          PRIMARY KEY(role,date));
        ''')

    def close(self):
        self.db.close()

    def get(self, key, default=None):
        row = self.db.execute('SELECT value FROM kv WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key, val):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO kv VALUES(?,?)', (key, json.dumps(val, ensure_ascii=False)))

    def event(self, key, role, ts, kind, ticker=None, qty=0., cash=0., receivable=0., fee=0., meta=None):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?,?,?,?)',
                (key, role, ts, kind, ticker, qty, cash, receivable, fee, json.dumps(meta or {}, ensure_ascii=False)))

    def has_event(self, key):
        return self.db.execute('SELECT 1 FROM events WHERE id=?', (key,)).fetchone() is not None

    def balance(self, role, tickers, cutoff=None):
        import numpy as np
        sql = 'SELECT * FROM events WHERE role=?'; args = [role]
        if cutoff:
            sql += ' AND ts<?'; args.append(cutoff)
        rows = self.db.execute(sql, args).fetchall()
        quantities = np.zeros(len(tickers)); cash = receivable = 0.
        for row in rows:
            cash += row['cash']; receivable += row['receivable']
            if row['ticker'] in tickers:
                quantities[tickers.index(row['ticker'])] += row['qty']
        return cash, receivable, quantities

    def new_order(self, key, role, ticker, direction, lots, lot,request=None):
        with self.db:
            self.db.execute('INSERT INTO orders(id,role,ticker,direction,lots,lot,created,status,response) VALUES(?,?,?,?,?,?,?,?,?)',
                (key, role, ticker, direction, lots, lot, utcnow(), 'PREPARED',json.dumps({'request':request}) if request else '{}'))

    def apply_order(self, key, response):
        row = self.db.execute('SELECT * FROM orders WHERE id=?', (key,)).fetchone()
        if row is None:
            raise RuntimeError('Неизвестная заявка')
        filled = int(response.get('lotsExecuted', 0)); gross = float(value(response.get('executedOrderPrice', {})))
        if filled < row['filled'] or filled > row['lots'] or gross < row['gross']-1e-6:
            raise RuntimeError('Немонотонное исполнение заявки')
        if filled and gross <= 0:
            raise RuntimeError('Исполнение без подтверждённой стоимости')
        broker_fee = float(value(response.get('executedCommission', {})))
        sign = 1 if row['direction'] == 'BUY' else -1
        delta_qty = sign*(filled-row['filled'])*row['lot']; delta_gross = gross-row['gross']
        # Execution ledger: Trader commission 0.05%, plus separate slippage 0.05%.
        rate=0. if row['ticker']=='TGLD@' else .0005
        old_fee = trade_commission_rub(row['gross'], rate)+row['gross']*.0005
        total_fee = trade_commission_rub(gross, rate)+gross*.0005
        delta_fee = total_fee-old_fee
        status = response.get('executionReportStatus', row['status'])
        with self.db:
            if delta_qty or abs(delta_gross) > 1e-8 or abs(delta_fee) > 1e-8:
                event_key = key+':'+str(filled)+':'+format(gross, '.9f')
                self.db.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)',
                    (event_key,row['role'],row['created'],'fill',row['ticker'],delta_qty,
                     -sign*delta_gross-delta_fee,0.,delta_fee,json.dumps({'order':key,'broker_fee':broker_fee})))
            self.db.execute('UPDATE orders SET status=?,filled=?,gross=?,broker_fee=?,response=? WHERE id=?',
                (status,filled,gross,broker_fee,json.dumps(response),key))

    def pending_orders(self):
        return self.db.execute("SELECT * FROM orders WHERE status NOT IN ('EXECUTION_REPORT_STATUS_FILL','EXECUTION_REPORT_STATUS_CANCELLED','EXECUTION_REPORT_STATUS_REJECTED')").fetchall()
