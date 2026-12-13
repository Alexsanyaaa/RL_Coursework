"""Use the common cash/dividend engine with dynamic fund lots and intraday shorts."""
import numpy as np
import pandas as pd
from .base_account import Account as BaseAccount


class Account(BaseAccount):
    def __init__(self,panel,start,end,costs,universal=False):
        super().__init__(panel,start,end,costs,allow_short=universal)
        self.universal=universal

    def advance(self,weights=None):
        previous=float(self.rows[-1]['equity']); old_peak=self.peak
        k=self.i+1
        if weights is not None:
            weights=np.asarray(weights,float).copy()
            allowed=getattr(self.p,'short_allowed',None)
            if allowed is not None:weights[(weights<0)&~allowed[k]]=0
        old_lots=self.p.lots
        try:
            daily_lots=getattr(self.p,'daily_lots',None)
            self.p.lots=old_lots if daily_lots is None else daily_lots[k]
            row=super().advance(weights)
            if self.universal and (self.units<0).any():
                # Every short closes at this day's actual close, paying the second side.
                target=np.maximum(self.units,0)
                c,s,slip,n=self._execute(target,self.p.closes[self.i],self.p.tradable[self.i])
                if (self.units<0).any():
                    raise RuntimeError('Intraday short could not close; simulation cannot assume an execution')
                eq=self.equity(self.p.closes[self.i])
                if eq<=self.costs.capital*.5:self.halted=True
                self.peak=max(old_peak,eq)
                self.billing.observe(pd.Timestamp(self.p.dates[self.i]).date(),eq)
                updated=self._row(self.i,row['commission']+c,row['service']+s,row['slippage']+slip,
                                  row['borrow'],row['dividend_accrued'],row['dividend_paid'],row['orders']+n)
                updated['log_return']=float(np.log(max(eq,1e-8)/max(previous,1e-8)))
                updated['rf']=row['rf']
                row.clear();row.update(updated)
            return row
        finally:
            self.p.lots=old_lots
