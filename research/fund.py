import math
import numpy as np
from .exposure import ExposureAccount
from .tariffs import trade_commission_rub,affordable_lots


class FundAccount(ExposureAccount):
    """Stocks at the original fee, TMON at zero brokerage; actual lot cash only."""
    def __init__(self,*args,parking=True,reserve=1000.,minimum=500.,**kwargs):
        self.parking,self.reserve,self.minimum=parking,reserve,minimum
        self._parking_only=False;self._stock_orders=0;self.stock_rows=[{'orders':0}]
        super().__init__(*args,**kwargs)
        if self.p.tickers[-1]!='TMON@':raise ValueError('Explicit TMON panel required')
    def _fill(self,target,prices,tradable):
        delta=np.where(tradable,np.asarray(target)-self.units,0.)
        if not np.any(abs(delta)>1e-8):return np.zeros(4)
        service=0.;billed=False
        commission=slip=0.;orders=0
        for j in np.argsort(delta,kind='stable'):
            qty=delta[j]
            lot=float(self.p.lots[j])
            if not np.isfinite(lot) or lot<=0 or lot!=np.floor(lot):raise ValueError('Invalid or unknown execution lot')
            qty=np.sign(qty)*np.floor((abs(qty)+1e-9)/lot)*lot
            if abs(qty)<1e-8:continue
            rate=0. if j==len(self.units)-1 else self.costs.commission
            price=float(prices[j])*(1+self.costs.slippage*np.sign(qty))
            if qty>0:
                available=self.cash-(self.billing.due if not billed else 0.)
                qty=min(qty,affordable_lots(available,price,self.p.lots[j],rate))
            else:qty=-min(-qty,self.units[j])
            if abs(qty)<1e-8:continue
            if qty<0 and not billed and self.cash-qty*price-trade_commission_rub(-qty*price,rate)<self.billing.due:continue
            if not billed:
                service=self.billing.charge_service();self.cash-=service;billed=True
            nominal=abs(qty)*price;fee=trade_commission_rub(nominal,rate)
            self.cash-=qty*price+fee;self.units[j]+=qty;self.billing.turnover+=nominal
            commission+=fee;slip+=abs(qty)*prices[j]*self.costs.slippage;orders+=1
            self._stock_orders+=int(j<len(self.units)-1)
        return np.array([commission,service,slip,orders],float)
    def _execute(self,target,prices,tradable):
        opening=self.i<self._fill_day;target=np.asarray(target,float).copy()
        if not opening or self.halted:
            result=self._fill(target,prices,tradable)
        else:
            stock_target=self.units[:-1].copy() if self._parking_only else target[:-1].copy()
            result=np.zeros(4)
            available=bool(self.parking and self.p.tradable[self.i,-1] and tradable[-1] and prices[-1]>0)
            delta=np.where(tradable[:-1],stock_target-self.units[:-1],0.)
            need=0.
            for qty,close in zip(delta,prices[:-1]):
                if abs(qty)>1e-8:
                    fill=close*(1+self.costs.slippage*np.sign(qty))
                    need+=qty*fill+trade_commission_rub(abs(qty)*fill,self.costs.commission)
            if available and self.units[-1]>0:
                deficit=max(0.,need+self.reserve-self.cash)
                lot=self.p.lots[-1];sale_price=prices[-1]*(1-self.costs.slippage)
                sell=min(self.units[-1],math.ceil(deficit/sale_price/lot)*lot)
                if sell>0:
                    wanted=self.units.copy();wanted[-1]-=sell;result+=self._fill(wanted,prices,tradable)
            wanted=self.units.copy();wanted[:-1]=stock_target
            result+=self._fill(wanted,prices,tradable)
            if available:
                price=prices[-1]*(1+self.costs.slippage);lot=self.p.lots[-1]
                buy=math.floor(max(0.,self.cash-self.reserve)/price/lot)*lot
                if buy*prices[-1]>=self.minimum:
                    wanted=self.units.copy();wanted[-1]+=buy;result+=self._fill(wanted,prices,tradable)
            if self.cash<-1e-6 or (self.units<-1e-8).any():raise ValueError('Fund parking created leverage')
        if opening:
            self._opening_units=self.units.copy();self._opening_equity=self.equity(prices)
        return tuple(result)
    def advance(self,weights=None):
        old=self.i;units=self.units.copy();previous=self.equity(self.p.closes[old])
        self._stock_orders=0
        self._parking_only=bool(self.parking and weights is None and not self.halted and self.cash>=self.reserve+self.minimum)
        try:row=super().advance(np.zeros(len(self.units)) if self._parking_only else weights)
        finally:self._parking_only=False
        self.stock_rows.append({'orders':self._stock_orders})
        row['stock_orders']=self._stock_orders;row['fund_orders']=int(row['orders'])-self._stock_orders
        k=self.i;pnl=units*(self.p.opens[k]-self.p.closes[old])+self._opening_units*(self.p.closes[k]-self.p.opens[k])
        for j,amount,_ in self.p.dividends.get(k,[]):pnl[j]+=units[j]*amount
        error=row['equity']-previous-pnl.sum()+sum(row[n] for n in ('commission','service','slippage','borrow'))
        if abs(error)>1e-6:raise ValueError('Fund accounting attribution does not reconcile')
        row['attribution_error']=float(error)
        return row
