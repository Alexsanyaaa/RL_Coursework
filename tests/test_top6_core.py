"""Core of the main configuration «top-6 of 31»: portfolio decoding, metrics, forward feed, server fixes, report benchmarks.

Fast tests run always.  The full reproduction of the published result needs the trained checkpoints in runs/
(not in git) and runs only with VKR_SLOW=1.
"""
import csv
import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server_current/app'))
sys.path.insert(0, str(ROOT / 'server_current/deployed_20261110'))

from research.short_horizon import server31  # noqa: E402
from research.short_horizon.continuous_allocator import statistics  # noqa: E402

TICKERS = ['GAZP', 'LKOH', 'MOEX', 'MTSS', 'RTKM', 'RTKMP', 'SBER', 'SBERP', 'SNGS', 'SNGSP', 'TATN', 'TATNP', 'YDEX', 'OZON', 'T', 'MDMG',
           'RENI', 'OZPH', 'X5', 'HEAD', 'POSI', 'ASTR', 'GEMC', 'TRNFP', 'PHOR', 'NVTK', 'ROSN', 'CHMF', 'NLMK', 'GMKN', 'PLZL', 'LQDT@']


def panel(eligible=None):
    e = np.ones((1, 32), bool) if eligible is None else eligible
    return SimpleNamespace(tickers=TICKERS, eligible=e)


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.topk = server31.TOPK
        server31.TOPK = 6

    def tearDown(self):
        server31.TOPK = self.topk

    def test_only_six_best_stocks_get_weight_and_weights_sum_to_one(self):
        scores = np.linspace(-1, 1, 31)
        w = server31.decode(panel(), 0, scores, 3.)
        self.assertEqual(int((w > 0).sum()), 6)
        self.assertAlmostEqual(float(w.sum()), 1.)
        self.assertEqual(set(np.flatnonzero(w)), set(range(25, 31)))
        self.assertEqual(w[-1], 0.)  # the fund slot is never a model target

    def test_issuer_cap_forty_percent_for_ordinary_and_preferred_together(self):
        scores = -np.ones(31)
        scores[TICKERS.index('SBER')] = scores[TICKERS.index('SBERP')] = 1.
        scores[[0, 1, 2, 3]] = .5
        w = server31.decode(panel(), 0, scores, 5.)
        self.assertLessEqual(w[TICKERS.index('SBER')] + w[TICKERS.index('SBERP')], .4 + 1e-9)
        self.assertAlmostEqual(float(w.sum()), 1.)

    def test_ineligible_stock_is_never_bought(self):
        eligible = np.ones((1, 32), bool)
        eligible[0, 30] = False
        scores = np.zeros(31)
        scores[30] = 1.
        w = server31.decode(panel(eligible), 0, scores, 3.)
        self.assertEqual(w[30], 0.)


class MetricTests(unittest.TestCase):
    def test_return_drawdown_and_sharpe_over_key_rate(self):
        equity = np.array([100., 110., 99., 121.])
        log = np.r_[0., np.diff(np.log(equity))]
        f = pd.DataFrame(dict(equity=equity, log_return=log, rf=np.r_[0., [.0005] * 3]))
        s = statistics(f)
        self.assertAlmostEqual(s['total_return'], .21)
        self.assertAlmostEqual(s['max_drawdown'], .1)
        ex = log[1:] - .0005
        self.assertAlmostEqual(s['excess_sharpe'], np.sqrt(252) * ex.mean() / ex.std(ddof=1))


class ForwardFeedTests(unittest.TestCase):
    def test_session_is_stored_only_after_seven_moscow_time_next_day(self):
        from research.forward_conc31.live_feed import cutoff
        before = datetime(2026, 11, 18, 3, 59, tzinfo=timezone.utc)  # 06:59 MSK
        after = datetime(2026, 11, 18, 4, 0, tzinfo=timezone.utc)    # 07:00 MSK
        self.assertEqual(cutoff(before), '2026-11-16')
        self.assertEqual(cutoff(after), '2026-11-17')


class SandboxFixTests(unittest.TestCase):
    def response(self, executed):
        q = lambda x: {'units': str(int(x)), 'nano': int(round((x - int(x)) * 1e9)), 'currency': 'rub'}
        return dict(lotsExecuted='3', lotsRequested='3', executedOrderPrice=q(executed),
                    initialSecurityPrice=q(42.), initialOrderPrice=q(42. * 10 * 3))

    def test_price_per_share_is_turned_into_order_total(self):
        from sandbox_fixes.order_price import fix_execution
        from live.api import value
        fixed = fix_execution(self.response(42.1))
        self.assertAlmostEqual(float(value(fixed['executedOrderPrice'])), 42.1 * 30, places=6)

    def test_order_total_is_left_unchanged(self):
        from sandbox_fixes.order_price import fix_execution
        r = self.response(1260.)
        self.assertEqual(fix_execution(r), r)

    def test_unknown_format_stops_instead_of_booking(self):
        from sandbox_fixes.order_price import fix_execution
        from live.api import ApiError
        with self.assertRaises(ApiError):
            fix_execution(self.response(600.))


class ReportBenchmarkTests(unittest.TestCase):
    def test_buy_and_hold_current_value_uses_quotes_and_needs_all_of_them(self):
        from forward_dashboard.benchmarks import current_value
        p = {'tickers': ['SBER', 'GAZP', 'LQDT']}
        b = {'_units': np.array([10., 0., 0.]), '_cash': 50.}
        self.assertEqual(current_value(p, b, {'SBER': {'price': 300.}}), 3050.)
        self.assertIsNone(current_value(p, b, {'GAZP': {'price': 100.}}))


class PackageTests(unittest.TestCase):
    def test_server_package_reproduces_research_decisions_exactly(self):
        with open(ROOT / 'models/top6_20261106/verification.csv', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r['agent'] for r in rows}, {'sac', 'ppo', 'td3'})
        for r in rows:
            self.assertEqual(float(r['max_equity_diff_rub']), 0.)
            self.assertLess(float(r['max_target_diff']), 1e-6)


@unittest.skipUnless(os.environ.get('VKR_SLOW'), 'set VKR_SLOW=1; needs trained checkpoints in runs/')
class ReproductionTests(unittest.TestCase):
    def test_deployed_sac_ensemble_2026_matches_published_result(self):
        s = server31
        saved = s.TOPK, s.PREFIX, s.TAG, s.SEEDS
        s.TOPK, s.PREFIX, s.TAG, s.SEEDS = 6, 'conc31', '16k', tuple(range(16))
        try:
            data, pol, temp, _, _ = s.ensemble('sac', 2026)
            st = statistics(s.play(data, pol, 2026, temp, .0005, '2026-10-20').account.frame())
        finally:
            s.TOPK, s.PREFIX, s.TAG, s.SEEDS = saved
        published = pd.read_csv(ROOT / 'results/top6_deployed_validation_test.csv')
        expected = published[(published.policy == 'sac') & (published.year == 2026)].total_return.item()
        self.assertEqual(temp, 3.)
        self.assertAlmostEqual(st['total_return'], expected, places=12)


if __name__ == '__main__':
    unittest.main()
