"""Same cash engine, actual0.05% execution costs and one shared subscription."""
import numpy as np
import pandas as pd
from research.base_account import Costs
from research.production_expansion.env import ExpandedAccount
from research.tariffs import BillingAccount,trade_commission_rub,affordable_lots,SHARED_ACCOUNTS


def monthly_share(accounts=SHARED_ACCOUNTS,index=0,total=390.):
    if int(accounts)!=accounts or accounts<1 or int(index)!=index or not 0<=index<accounts:
        raise ValueError('Invalid shared subscription allocation')
    cents=int(round(total*100));base,remainder=divmod(cents,int(accounts))
    return (base+int(index<remainder))/100


class SharedSubscription(BillingAccount):
    """The owner fixed390/month for the cohort, including non-trading strategies."""
    def __init__(self,anchor,capital,accounts,index=0):
        super().__init__(anchor,capital,390.,share=1/accounts)
        self.allocated=monthly_share(accounts,index)
        self.arrears=0.;self.suspended=False

    @property
    def due(self):return 0. if self.suspended else self.arrears+(0. if self.service_paid else self.allocated)

    def observe(self,day,assets):
        old_period=self.period;old_paid=self.service_paid
        super().observe(day,assets)
        passed=self.period-old_period
        if passed:
            self.arrears+=self.allocated*(passed-1+int(not old_paid))

    def charge_service(self):
        if self.suspended:return 0.
        paid=self.due;self.arrears=0.;self.service_paid=True
        return paid


class TraderAccount(ExpandedAccount):
    def __init__(self,p,start,end,slip=.0005,capital=100000.,accounts=SHARED_ACCOUNTS,account_index=0):
        if p.tickers[-1]!='LQDT@':raise ValueError('This tariff scenario explicitly prices LQDT')
        self.accounts=accounts;self.account_index=account_index;self.fund_fee=.0005
        costs=Costs(capital,.0005,390.,slip,fee_share=1/accounts)
        super().__init__(p,start,end,costs,universal=False)
        self.billing=SharedSubscription(pd.Timestamp(p.dates[start]).date(),capital,accounts,account_index)
        self.stock_fees=self.fund_fees=self.stock_turnover=0.
        self.subscription_funding_orders=0

    def _fill(self,target,prices,tradable):
        before=self.units[-1];result=np.zeros(4);billed=False
        delta=np.where(tradable,np.asarray(target)-self.units,0.)
        for j in np.argsort(delta,kind='stable'):
            lot=float(self.p.lots[j])
            if not np.isfinite(lot) or lot<=0 or lot!=np.floor(lot):raise ValueError('Invalid dated lot')
            qty=np.sign(delta[j])*np.floor((abs(delta[j])+1e-9)/lot)*lot
            if abs(qty)<1e-8:continue
            rate=self.fund_fee if j==len(self.units)-1 else self.costs.commission
            price=float(prices[j])*(1+self.costs.slippage*np.sign(qty))
            if qty>0:qty=min(qty,affordable_lots(self.cash-(self.billing.due if not billed else 0.),price,lot,rate))
            else:qty=-min(-qty,self.units[j])
            if abs(qty)<1e-8:continue
            nominal=abs(qty)*price;fee=trade_commission_rub(nominal,rate)
            if qty<0 and not billed and self.cash-qty*price-fee<self.billing.due:continue
            if not billed:
                service=self.billing.charge_service();self.cash-=service;result[1]+=service;billed=True
            self.cash-=qty*price+fee;self.units[j]+=qty;self.billing.turnover+=nominal
            result[0]+=fee;result[2]+=abs(qty)*prices[j]*self.costs.slippage;result[3]+=1
            if j==len(self.units)-1:self.fund_fees+=fee
            else:
                self.stock_fees+=fee;self.stock_turnover+=nominal;self._stock_orders+=1
        nominal=abs(self.units[-1]-before)*prices[-1]
        self._fund_turnover+=nominal;self._fund_slippage+=nominal*self.costs.slippage
        return result

    def _sale_quantity(self,j,needed,prices):
        lot=float(self.p.lots[j]);maximum=int(np.floor((self.units[j]+1e-9)/lot))
        price=prices[j]*(1-self.costs.slippage)
        rate=self.fund_fee if j==len(self.units)-1 else self.costs.commission
        def net(n):return n*lot*price-trade_commission_rub(n*lot*price,rate)
        if maximum<=0:return 0.
        if net(maximum)<needed:return maximum*lot
        low,high=1,maximum
        while low<high:
            middle=(low+high)//2
            if net(middle)>=needed:high=middle
            else:low=middle+1
        return low*lot

    def _before_open(self,index,prices,tradable):
        due=self.billing.due
        if due==0:return 0.,0.,0.,0
        result=np.zeros(4)
        if self.cash+1e-9<due:
            # Group expense is known before the session. Sell existing liquid
            # fund holdings first, then only enough held stock to settle it.
            candidates=[len(self.units)-1]+list(np.argsort(-self.units[:-1]*prices[:-1],kind='stable'))
            self.billing.suspended=True
            try:
                for j in candidates:
                    if self.cash+1e-9>=due:break
                    if not tradable[j] or self.units[j]<=0:continue
                    quantity=self._sale_quantity(j,due-self.cash,prices)
                    if quantity<=0:continue
                    target=self.units.copy();target[j]-=quantity
                    filled=self._fill(target,prices,tradable);result+=filled
                    self.subscription_funding_orders+=int(filled[3])
            finally:self.billing.suspended=False
        if self.cash+1e-7<due:raise ValueError('Cannot pay subscription from observed tradable holdings without borrowing')
        paid=self.billing.charge_service();self.cash-=paid;result[1]+=paid
        self._opening_units=self.units.copy();self._opening_equity=self.equity(prices)
        return tuple(result)

    def _execute(self,target,prices,tradable):
        opening=self.i<self._fill_day;target=np.asarray(target,float).copy()
        if not opening or self.halted:result=self._fill(target,prices,tradable)
        else:
            stock_target=self.units[:-1].copy() if self._parking_only else target[:-1].copy()
            result=np.zeros(4)
            available=bool(self.parking and self.p.tradable[self.i,-1] and tradable[-1] and prices[-1]>0)
            delta=np.where(tradable[:-1],stock_target-self.units[:-1],0.)
            need=sum(qty*price*(1+self.costs.slippage*np.sign(qty))+
                     trade_commission_rub(abs(qty)*price*(1+self.costs.slippage*np.sign(qty)),self.costs.commission)
                     for qty,price in zip(delta,prices[:-1]) if abs(qty)>1e-8)
            if available and self.units[-1]>0:
                deficit=max(0.,need+self.billing.due+self.reserve-self.cash)
                sell=self._sale_quantity(len(self.units)-1,deficit,prices) if deficit>0 else 0.
                if sell>0:
                    wanted=self.units.copy();wanted[-1]-=sell;result+=self._fill(wanted,prices,tradable)
            wanted=self.units.copy();wanted[:-1]=stock_target;result+=self._fill(wanted,prices,tradable)
            if available:
                price=prices[-1]*(1+self.costs.slippage);lot=self.p.lots[-1]
                cash=max(0.,self.cash-self.reserve-self.billing.due)
                buy=affordable_lots(cash,price,lot,self.fund_fee)
                if buy*prices[-1]>=self.minimum:
                    wanted=self.units.copy();wanted[-1]+=buy;result+=self._fill(wanted,prices,tradable)
        if opening:self._opening_units=self.units.copy();self._opening_equity=self.equity(prices)
        if self.cash<-1e-6 or (self.units<-1e-8).any():raise ValueError('Trader execution created debt or shorts')
        return tuple(result)

    def advance(self,weights=None):
        self.stock_fees=self.fund_fees=self.stock_turnover=0.;self.subscription_funding_orders=0
        row=super().advance(weights)
        row['fund_net_pnl_rub']-=self.fund_fees;row['stock_net_pnl_rub']+=self.fund_fees
        row.update(stock_commission_rub=self.stock_fees,fund_commission_rub=self.fund_fees,
                   stock_turnover_rub=self.stock_turnover,subscription_funding_orders=self.subscription_funding_orders)
        if abs(row['commission']-self.stock_fees-self.fund_fees)>1e-7:raise ValueError('Commission attribution mismatch')
        return row
