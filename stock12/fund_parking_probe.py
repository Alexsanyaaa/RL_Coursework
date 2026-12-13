"""Frozen-policy fund residual ablation; alternative funds are explicitly risky."""
import json
import pandas as pd
from .checksum import sha256
from .exposure import ExposureAccount
from .fund import FundAccount
from .panel import ROOT,overlay


class ParkingAccount(FundAccount):
    """Reuse unchanged lot/next-open/fee ledger for one explicitly named fund."""
    def __init__(self,*args,parking=True,reserve=1000.,minimum=500.,**kwargs):
        self.parking,self.reserve,self.minimum=parking,reserve,minimum
        self._parking_only=False
        self._stock_orders=0
        self.stock_rows=[{'orders':0}]
        ExposureAccount.__init__(self,*args,**kwargs)
        if self.p.tickers[-1] not in {'TMON@','TRUR@','TGLD@'}:
            raise ValueError('Unverified fund/fee instrument')

    def _fill(self,target,prices,tradable):
        before=self.units[-1]
        result=super()._fill(target,prices,tradable)
        nominal=abs(self.units[-1]-before)*prices[-1]
        self._fund_turnover+=nominal
        self._fund_slippage+=nominal*self.costs.slippage
        return result

    def advance(self,weights=None):
        old=self.i
        old_units=self.units[-1]
        previous=self.equity(self.p.closes[old])
        self._fund_turnover=self._fund_slippage=0.
        row=super().advance(weights)
        # This strategy issues at most a few fund orders/day; the15-order free limit must hold.
        if row['fund_orders']>15:
            raise ValueError('Fund free-order limit exceeded; tariff model required')
        k=self.i
        price_pnl=old_units*(self.p.opens[k,-1]-self.p.closes[old,-1])+self._opening_units[-1]*(self.p.closes[k,-1]-self.p.opens[k,-1])
        row['fund_price_pnl_rub']=float(price_pnl)
        row['fund_slippage_rub']=float(self._fund_slippage)
        row['fund_net_pnl_rub']=float(price_pnl-self._fund_slippage)
        row['stock_net_pnl_rub']=float(row['equity']-previous-row['fund_net_pnl_rub'])
        row['fund_turnover_rub']=float(self._fund_turnover)
        return row


def fund_panel(base,symbol):
    if symbol=='TMON':
        return base
    folder=ROOT/'data/funds_snapshot_20261026'
    events=json.loads((ROOT/f'data/fund_distributions_20261026/{symbol}.json').read_text(encoding='utf8'))
    if events['response']['dividends']:
        raise ValueError('Fund payouts require explicit cash-flow modelling')
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    item=next(x for x in manifest['instruments'] if x['symbol']==symbol)
    path=folder/f'{symbol}.csv'
    if sha256(path)!=item['sha256']:
        raise ValueError('Fund history changed')
    raw=pd.read_csv(path)
    if not raw.is_complete.all():
        raise ValueError('Incomplete fund candle')
    p=overlay(base,raw)
    p.tickers=(*p.tickers[:-1],item['ticker'])
    return p
