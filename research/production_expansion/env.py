"""Existing cash engine and daily target logic with an explicit expanded selector."""
import numpy as np
from research.exposure import ExposureAccount
from research.fund_parking_probe import ParkingAccount


class ExpandedAccount(ParkingAccount):
    def __init__(self,*args,**kwargs):
        self.parking=True;self.reserve=1000.;self.minimum=500.;self._parking_only=False;self._stock_orders=0
        self.stock_rows=[{'orders':0}]
        ExposureAccount.__init__(self,*args,**kwargs)
        if self.p.tickers[-1] not in ('LQDT@','TGLD@'):raise ValueError('Unknown fund scenario')
        self.splits_applied=[]

    def advance(self,weights=None):
        old=self.i;k=old+1;adjusted=[]
        # Preserve NAV across nominal share-count changes. Prior feature arrays remain immutable.
        for j,day,factor in self.p.split_events:
            if self.p.dates[old]<day<=self.p.dates[k]:
                quantity=self.units[j]*factor
                if abs(quantity-round(quantity))>1e-7:raise ValueError('Fractional split quantity requires explicit cash-in-lieu')
                previous=self.p.closes[old,j];adjusted.append((j,previous))
                self.p.closes[old,j]=previous/factor;self.units[j]=round(quantity)
                self.splits_applied.append((str(day),self.p.tickers[j],factor))
        try:
            row=super().advance(weights)
            held=self._opening_units[:-1]>1e-8
            row['stock_positions']=int(held.sum())
            row['new_positions']=int(held[12:].sum())
            row['held_stock_tickers']=[self.p.tickers[j] for j in np.flatnonzero(held)]
            return row
        finally:
            for j,price in adjusted:self.p.closes[old,j]=price


def bounds(p,first,last):
    ids=np.flatnonzero((p.dates>=np.datetime64(first))&(p.dates<=np.datetime64(last)))
    if len(ids)<3:raise ValueError('Insufficient dates for requested slice')
    return int(ids[0]),int(ids[-1])
