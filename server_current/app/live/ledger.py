from datetime import datetime, timedelta, time, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio_lab.account import Costs
from live.feed import MSK
from live.store import utcnow
from live.api import value, ApiError


def day_time(day, hour=0):
    return datetime.combine(pd.Timestamp(day).date(),time(hour),MSK).astimezone(timezone.utc).isoformat()


def cutoff(day):
    return day_time(pd.Timestamp(day)+pd.Timedelta(days=1))


def accrue(store, panel, calendars, roles, asof):
    initial = store.get('config')['initial_signal_date']
    for ticker, calendar in calendars.items():
        j=panel.tickers.index(ticker)
        for event in calendar:
            buy=event.get('lastBuyDate','')[:10]; amount=float(value(event.get('dividendNet',{})))
            if not buy or amount <= 0:
                continue
            dates=np.flatnonzero((panel.dates > np.datetime64(buy)) & panel.tradable[:,j])
            if not len(dates):
                continue
            ex=str(panel.dates[dates[0]])
            if ex <= initial or ex > asof:
                continue
            due=event.get('paymentDate','')[:10]
            estimated=False
            if not due:
                record=event.get('recordDate','')[:10]
                if not record:
                    raise ApiError('Нет даты выплаты дивиденда '+ticker)
                due=str((pd.Timestamp(record)+pd.Timedelta(days=30)).date()); estimated=True
            for role in roles:
                if ex<=store.get('initial_signal_date:'+role,initial):continue
                key=f'div:{role}:{ticker}:{buy}'
                _,_,units=store.balance(role,panel.tickers,day_time(ex))
                entitlement=float(units[j])*amount
                store.event(key,role,day_time(ex,9),'dividend_accrued',ticker,receivable=entitlement,
                    meta=dict(buy=buy,ex=ex,due=due,amount=amount,estimated=estimated,quantity=float(units[j])))


def payouts(store, now, fund):
    day=now.astimezone(MSK).date().isoformat()
    for row in store.db.execute("SELECT * FROM events WHERE kind='dividend_accrued' AND receivable>0").fetchall():
        import json
        metadata=json.loads(row['meta']); key='pay:'+row['id']
        if metadata['due'] <= day and not store.has_event(key):
            fund(row['role'],key,row['receivable'])
            store.event(key,row['role'],utcnow(),'dividend_paid',row['ticker'],
                cash=row['receivable'],receivable=-row['receivable'],meta=metadata)


class AccountView:
    def __init__(self, store, role, panel, asof):
        self.p=panel; self.i=int(np.flatnonzero(panel.dates==np.datetime64(asof))[0])
        self.cash,self.receivable,self.units=store.balance(role,panel.tickers,cutoff(asof))
        # A fresh sandbox account can be created after the signal close but
        # before its next-open decision. Its capital is known at decision time.
        if store.get('reset_signal_date:'+role)==asof and self.cash==0 and not np.any(self.units):
            initial=store.db.execute("SELECT cash FROM events WHERE role=? AND kind='initial_capital' ORDER BY ts LIMIT 1",(role,)).fetchone()
            if initial and initial['cash']>0:self.cash=float(initial['cash'])
        self.costs=Costs(capital=100000,commission=.0005,service=0,slippage=.0005)
        self.billing=SimpleNamespace(due=0.)
        rows=store.db.execute('SELECT * FROM daily WHERE role=? AND date<=? ORDER BY date',(role,asof)).fetchall()
        self.peak=max([100000.]+[r['equity'] for r in rows])
        self.rows=[{'orders':r['stock_orders']} for r in rows] or [{'orders':0}]
        self.stock_rows=self.rows

    def equity(self,prices):
        return float(self.cash+self.receivable+np.dot(self.units,prices))

    def weights(self):
        return self.units*self.p.closes[self.i]/max(self.equity(self.p.closes[self.i]),1.)


def mark_daily(store,panel,roles,asof):
    initial=store.get('config')['initial_signal_date']
    for role in roles:
        first=store.get('initial_signal_date:'+role,initial)
        for i in np.flatnonzero((panel.dates>=np.datetime64(first))&(panel.dates<=np.datetime64(asof))):
            date=str(panel.dates[i]); cash,receivable,units=store.balance(role,panel.tickers,cutoff(date))
            equity=float(cash+receivable+np.dot(units,panel.closes[i]))
            count=store.db.execute("SELECT COUNT(DISTINCT json_extract(meta,'$.order')) FROM events WHERE role=? AND kind='fill' AND ticker NOT IN ('LQDT','TGLD@') AND ts>=? AND ts<?",(role,day_time(date),cutoff(date))).fetchone()[0]
            days=0 if date==first else int((panel.dates[i]-panel.dates[i-1])/np.timedelta64(1,'D'))
            rf=float(np.log1p(panel.rate[max(0,i-1)])*days/365)
            with store.db:
                store.db.execute('INSERT OR REPLACE INTO daily VALUES(?,?,?,?,?,?,?)',(role,date,equity,cash,receivable,count,rf))


def report(store):
    result=[]
    for role in store.get('config',{}).get('roles',('sac_primary','ppo_reference','td3_reference','buy_hold')):
        rows=store.db.execute('SELECT * FROM daily WHERE role=? ORDER BY date',(role,)).fetchall()
        if not rows:
            continue
        eq=np.array([r['equity'] for r in rows]); returns=np.diff(np.log(np.maximum(eq,1e-8)))
        excess=returns-np.array([r['rf'] for r in rows[1:]])
        sharpe=float(excess.mean()/excess.std(ddof=1)*np.sqrt(252)) if len(excess)>=2 and excess.std(ddof=1)>1e-12 else None
        result.append(dict(strategy=role,asof=rows[-1]['date'],sessions=len(rows)-1,equity=eq[-1],
            total_return=float(eq[-1]/100000-1),max_drawdown=float((1-eq/np.maximum.accumulate(eq)).max()),
            excess_sharpe=sharpe,statistics='preliminary' if len(excess)<60 else 'descriptive'))
    return result
