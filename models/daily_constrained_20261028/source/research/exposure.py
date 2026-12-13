import numpy as np
from .dynamic_account import Account

class ExposureAccount(Account):
    """Record opening holdings without changing the frozen financial engine."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self._fill_day=self.i

    def _execute(self,target,prices,tradable):
        result=super()._execute(target,prices,tradable)
        if self.i<self._fill_day:
            self._opening_units=self.units.copy();self._opening_equity=self.equity(prices)
        return result

    def advance(self,weights=None):
        self._fill_day=self.i+1;opened=self.p.opens[self._fill_day]
        self._opening_units=self.units.copy()
        accrued=sum(self.units[j]*amount for j,amount,_ in self.p.dividends.get(self._fill_day,[]))
        self._opening_equity=self.equity(opened)+accrued
        row=super().advance(weights)
        w=self._opening_units*opened/max(self._opening_equity,1.)
        row['stock_opening_exposure']=float(w[:-1].sum())
        row['fund_opening_exposure']=float(w[-1])
        return row
