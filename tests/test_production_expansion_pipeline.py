import unittest
from types import SimpleNamespace
import numpy as np

from research.production_expansion.env import ExpandedAccount
from research.base_account import Costs


def market():
    n=32;dates=np.arange(np.datetime64('2025-03-24'),np.datetime64('2025-03-31'))
    prices=np.full((len(dates),n),100.);prices[:,-1]=1.;prices[2:,12]=10.
    return SimpleNamespace(tickers=tuple([f'S{i}' for i in range(31)]+['LQDT@']),dates=dates,
        opens=prices.copy(),closes=prices.copy(),tradable=np.ones_like(prices,dtype=bool),
        eligible=np.ones_like(prices,dtype=bool),lots=np.ones(n),daily_lots=np.ones_like(prices),
        shortable=np.zeros(n,bool),short_allowed=np.zeros_like(prices,dtype=bool),rate=np.zeros(len(dates)),
        dividends={1:[(12,2.,dates[4])]},split_events=[(12,dates[2],10)])


class ProductionExpansionPipelineTests(unittest.TestCase):
    def test_entitlement_survives_split_and_sale_before_payment(self):
        p=market();a=ExpandedAccount(p,0,6,Costs(100000.,0.,0.,0.),universal=False)
        a.units[12]=10;a.cash-=1000
        a.advance(None)
        self.assertEqual(a.receivable,20.)
        a.advance(None)
        self.assertEqual(a.units[12],100)
        self.assertEqual(a.receivable,20.)
        self.assertAlmostEqual(a.rows[-1]['equity'],100020.,places=6)
        a.advance(np.zeros(32))
        self.assertEqual(a.units[12],0)
        self.assertEqual(a.receivable,20.)
        a.advance(None)
        self.assertEqual(a.receivable,0.)
        self.assertEqual(a.rows[-1]['dividend_paid'],20.)
        self.assertAlmostEqual(a.rows[-1]['equity'],100020.,places=6)
        self.assertLess(abs(a.rows[-1]['attribution_error']),1e-7)
        self.assertEqual(p.closes[1,12],100.)

    def test_unknown_execution_lot_does_not_disable_signal_or_create_fill(self):
        p=market();p.split_events=[];p.dividends={};p.tradable[1,12]=False
        a=ExpandedAccount(p,0,6,Costs(100000.,0.,0.,0.),universal=False)
        target=np.zeros(32);target[12]=.4
        a.advance(target)
        self.assertTrue(p.eligible[0,12])
        self.assertEqual(a.units[12],0.)
        self.assertGreater(a.units[-1],0.)
        self.assertGreaterEqual(a.cash,0.)


if __name__=='__main__':unittest.main()
