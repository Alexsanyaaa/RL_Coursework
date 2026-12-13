from datetime import date
from types import SimpleNamespace
import unittest

import numpy as np

from research.base_account import Account, trader_costs
from research.tariffs import BillingAccount, SHARED_ACCOUNTS


def panel():
    n = 3
    return SimpleNamespace(dates=np.array(['2026-01-05', '2026-01-06', '2026-01-07'], dtype='datetime64[D]'),
        tickers=('SBER',), opens=np.full((n, 1), 100.), closes=np.full((n, 1), 100.),
        tradable=np.ones((n, 1), bool), eligible=np.ones((n, 1), bool), lots=np.ones(1),
        rate=np.zeros(n), dividends={}, shortable=None)


class TraderTariffTests(unittest.TestCase):
    def test_costs_are_trader_with_shared_monthly_fee(self):
        c = trader_costs(.0005)
        self.assertEqual((c.commission, c.service), (.0005, 390.))
        self.assertAlmostEqual(c.fee_share, 1 / SHARED_ACCOUNTS)

    def test_shared_fee_and_scaled_exemptions(self):
        b = BillingAccount(date(2026, 1, 5), 300000., 390., share=1 / 7)
        self.assertEqual(b.due, 55.71)
        b.charge_service()
        b.observe(date(2026, 2, 5), 300000.)  # January assets stayed above 1.5M / 7
        self.assertEqual(b.due, 0.)
        b.observe(date(2026, 3, 5), 100000.)  # February minimum also above; March fee waived
        self.assertEqual(b.due, 0.)
        b.observe(date(2026, 4, 5), 100000.)  # March minimum below 1.5M / 7
        self.assertEqual(b.due, 55.71)

    def test_first_trade_pays_fee_share_and_trader_commission(self):
        a = Account(panel(), 0, 2, trader_costs(0., capital=10000., accounts=10))
        row = a.advance(np.array([.5]))
        self.assertEqual(row['service'], 39.)
        self.assertAlmostEqual(row['commission'], round(a.units[0] * 100 * .0005, 2))
        row = a.advance(None)
        self.assertEqual(row['service'], 0.)


if __name__ == '__main__':
    unittest.main()
