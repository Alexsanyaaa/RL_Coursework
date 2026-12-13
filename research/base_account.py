"""One RUB account: cash, lots, dividends receivable/payable and aggregate fees."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .tariffs import BillingAccount,trade_commission_rub,overnight_fee_rub,affordable_lots,TRADER_STOCK_RATE,TRADER_MONTHLY_FEE,SHARED_ACCOUNTS


@dataclass(frozen=True)
class Costs:
    capital: float = 100000.0
    commission: float = .0005
    service: float = 390.0
    slippage: float = .0005  # fixed 5 bps EACH execution; sensitivity uses 10 bps
    fee_share: float = 1.0  # share of the investor-wide monthly service fee



def trader_costs(slippage, capital=100000.0, accounts=SHARED_ACCOUNTS):
    """Tariff «Трейдер»: 0.05% per stock trade, one 390 RUB monthly fee shared by all accounts."""
    return Costs(capital=capital, commission=TRADER_STOCK_RATE, service=TRADER_MONTHLY_FEE,
                 slippage=slippage, fee_share=1 / accounts)

class Account:
    def __init__(self, panel, start, end, costs=Costs(), allow_short=False):
        self.p, self.i, self.end, self.costs = panel, start, end, costs
        self.allow_short = allow_short
        self.units = np.zeros(len(panel.tickers))
        self.cash = costs.capital
        self.pending = []
        self.billing = BillingAccount(pd.Timestamp(panel.dates[start]).date(),costs.capital,costs.service,costs.fee_share)
        self.peak = costs.capital
        self.halted = False
        self.rows = [self._row(start,0,0,0,0,0,0,0)]

    @property
    def receivable(self):
        return sum(amount for _,amount in self.pending)

    def equity(self, prices):
        return float(self.cash + np.dot(self.units,prices) + self.receivable)

    def weights(self):
        return self.units*self.p.closes[self.i]/max(self.equity(self.p.closes[self.i]),1e-8)

    def _execute(self, target, prices, tradable):
        delta = np.where(tradable,target-self.units,0)
        if not np.any(abs(delta) > 1e-8):
            return 0.,0.,0.,0
        service = 0.
        billed = False
        commission = slip = 0.
        orders = 0
        # Sell first, then buy; no borrowing for additional long shares.
        for j in np.argsort(delta,kind='stable'):
            qty = delta[j]
            # A change in the exchange lot can leave an odd position; normal
            # trading may only execute whole current lots, including sales.
            lot = float(self.p.lots[j])
            if not np.isfinite(lot) or lot <= 0 or lot != np.floor(lot):
                raise ValueError('Invalid or unknown execution lot')
            qty = np.sign(qty)*np.floor((abs(qty)+1e-9)/lot)*lot
            if abs(qty) < 1e-8:
                continue
            price = prices[j]*(1+self.costs.slippage*np.sign(qty))
            if qty > 0 and target[j] > 0:
                cover = max(0., -self.units[j])
                available = self.cash - (self.billing.due if not billed else 0.)
                affordable = affordable_lots(available, price, self.p.lots[j], self.costs.commission)
                qty = min(qty, max(cover, affordable))
            if abs(qty) < 1e-8:
                continue
            if qty < 0 and not self.allow_short and not billed:
                proceeds = -qty * price - trade_commission_rub(-qty * price, self.costs.commission)
                if self.cash + proceeds < self.billing.due:
                    continue
            if not billed:
                service = self.billing.charge_service()
                self.cash -= service
                billed = True
            nominal = abs(qty)*price
            fee = trade_commission_rub(nominal,self.costs.commission)
            self.cash -= qty*price+fee
            self.units[j] += qty
            self.billing.turnover += nominal
            commission += fee
            slip += abs(qty)*prices[j]*self.costs.slippage
            orders += 1
        return commission,service,slip,orders

    def advance(self, weights=None):
        if self.i >= self.end:
            raise RuntimeError('account episode finished')
        p = self.p; old = self.i; k = old+1
        previous = self.equity(p.closes[old])
        day = pd.Timestamp(p.dates[k]).date()
        self.billing.observe(day,previous)
        days = int((p.dates[k]-p.dates[old])/np.timedelta64(1,'D'))
        # Aggregate uncovered exposure, one tariff bracket for the account.
        uncovered = float(np.dot(np.maximum(-self.units,0),p.closes[old])+max(-self.cash,0))
        borrow = overnight_fee_rub(uncovered)*days
        self.cash -= borrow
        accrued = 0.
        for j,amount,due in p.dividends.get(k,[]):
            value = float(self.units[j]*amount)  # short => dividend compensation liability
            if value:
                self.pending.append((due,value)); accrued += value
        paid = sum(amount for due,amount in self.pending if due <= p.dates[k])
        self.pending = [(due,amount) for due,amount in self.pending if due > p.dates[k]]
        self.cash += paid
        opened = p.opens[k]
        self.billing.observe(day,self.equity(opened))
        comm, service, slip, orders = self._before_open(k, opened, p.tradable[k])
        if self.halted or self.equity(opened) <= self.costs.capital*.5:
            self.halted = True
            weights = np.zeros(len(self.units))
        if weights is not None:
            w = np.asarray(weights,float)
            if w.shape != self.units.shape or not np.isfinite(w).all() or np.abs(w).sum() > 1.000001:
                raise ValueError('weights must be finite with gross exposure <= 1')
            if not self.allow_short and (w < -1e-9).any():
                raise ValueError('shorts forbidden')
            if p.shortable is not None and ((w < 0) & ~p.shortable).any():
                raise ValueError('short unavailable in the configured broker snapshot')
            # Receivables count in wealth but are unavailable for purchases.
            investable = max(0.,self.equity(opened)-max(self.receivable,0)-self.billing.due-1)
            budget = investable/(1+self.costs.commission+self.costs.slippage)
            target = np.sign(w)*np.floor(np.abs(w)*budget/opened/p.lots)*p.lots
            # A pair order is a basket: do not open just one leg if another cannot fill.
            unavailable = (~p.tradable[k]) & (np.abs(target-self.units)>1e-8)
            if not (self.allow_short and unavailable.any()):
                c,s,sl,n = self._execute(target,opened,p.tradable[k])
                comm+=c; service+=s; slip+=sl; orders+=n
        self.i = k
        marked = self.equity(p.closes[k])
        if marked <= self.costs.capital*.5:
            self.halted = True
        gross = np.abs(self.units*p.closes[k]).sum()/max(marked,1)
        if gross > 2:
            self.halted = True
        if k == self.end or self.halted:
            a,b,c,n = self._execute(np.zeros(len(self.units)),p.closes[k],p.tradable[k])
            comm+=a; service+=b; slip+=c; orders+=n
        self.peak = max(self.peak,self.equity(p.closes[k]))
        self.billing.observe(day,self.equity(p.closes[k]))
        row = self._row(k,comm,service,slip,borrow,accrued,paid,orders)
        row['log_return'] = float(np.log(max(row['equity'],1e-8)/max(previous,1e-8)))
        row['rf'] = float(np.log1p(p.rate[old]*days/365))
        self.rows.append(row)
        return row

    def _before_open(self, index, prices, tradable):
        """Optional account expenses after earned dividends, before portfolio orders.

        Legacy accounts keep their original trade-triggered billing. A shared
        household subscription can be charged independently of this strategy's
        turnover by overriding this hook. Execution quotes are already current.
        """
        return 0., 0., 0., 0

    def _row(self,i,commission,service,slippage,borrow,accrued,paid,orders):
        eq = self.equity(self.p.closes[i])
        return dict(date=str(self.p.dates[i]),equity=eq,cash=self.cash,receivable=self.receivable,
                    commission=commission,service=service,slippage=slippage,borrow=borrow,
                    dividend_accrued=accrued,dividend_paid=paid,orders=orders,
                    gross_exposure=float(np.abs(self.units*self.p.closes[i]).sum()/max(eq,1)),
                    drawdown=float(1-eq/self.peak),halted=self.halted,log_return=0.,rf=0.)

    def frame(self):
        return pd.DataFrame(self.rows)
