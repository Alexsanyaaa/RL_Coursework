"""Agents on 12 stocks (21-session and daily): server rules = research rules, weights = server weights, daily rules.

The full reproduction of the published results runs only with VKR_SLOW=1 (a few minutes).
"""
import ast
import hashlib
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from stock12.tools.daily_cash_guard import lot_aware_proposal, cash_guard_target
from stock12.tools.daily_stock_guard import guarded_target, NORMAL_FLOOR, BEAR_FLOOR

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / 'server_current/app/live'
TICKERS = ['GAZP', 'LKOH', 'MOEX', 'MTSS', 'RTKM', 'RTKMP', 'SBER', 'SBERP', 'SNGS', 'SNGSP', 'TATN', 'TATNP', 'TGLD@']


def function(path, name):
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
            return ast.dump(node, include_attributes=False)


class ServerMatchesResearchTests(unittest.TestCase):
    def test_daily_rules_on_server_are_the_evaluated_rules(self):
        for name, module in [('lot_aware_proposal', 'daily_cash_guard'), ('cash_guard_target', 'daily_cash_guard'),
                             ('protect_unavailable_fund', 'daily_cash_guard'), ('guarded_target', 'daily_stock_guard'),
                             ('is_bear', 'daily_stock_guard')]:
            research = function(ROOT / f'stock12/tools/{module}.py', name)
            self.assertIsNotNone(research, name)
            self.assertEqual(research, function(SERVER / 'daily_candidate.py', name), name)

    def test_21_session_weights_on_server_are_the_evaluated_weights(self):
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        for algo in ('ppo', 'sac', 'td3'):
            for seed in range(4):
                for rank in (0, 1):
                    self.assertEqual(digest(ROOT / f'models/periodic21/2026/{algo}/seed{seed}_rank{rank}.npz'),
                                     digest(SERVER / f'assets/six_models_20261027/{algo}_seed{seed}_rank{rank}.npz'))


class DailyRuleTests(unittest.TestCase):
    def panel(self, closes, lots):
        return SimpleNamespace(tickers=TICKERS, eligible=np.ones((1, 13), bool), closes=np.array([closes]), lots=np.array(lots, float))

    def test_minimum_stock_share_is_enforced_even_on_hold(self):
        current = np.r_[np.full(12, .5 / 12), 0.]
        proposal = np.r_[np.full(12, 1 / 12), 0.]
        target, guarded, floor = guarded_target(current, proposal, None, False)
        self.assertTrue(guarded)
        self.assertAlmostEqual(float(target[:-1].sum()), NORMAL_FLOOR)
        target, guarded, floor = guarded_target(current, proposal, None, True)
        self.assertAlmostEqual(float(target[:-1].sum()), BEAR_FLOOR)

    def test_extra_cash_buys_only_cheap_lots_of_different_issuers(self):
        closes = [120, 6000, 200, 180, 45, 46, 300, 300, 25, 42, 600, 590, 13]
        lots = [10, 1, 10, 10, 10, 10, 1, 1, 100, 10, 1, 1, 1]
        proposal = np.r_[np.full(12, 1 / 12), 0.]
        w = lot_aware_proposal(self.panel(closes, lots), 0, proposal, 100000.)
        chosen = [TICKERS[j] for j in np.flatnonzero(w)]
        self.assertLessEqual(len(chosen), 5)
        for j in np.flatnonzero(w):
            self.assertLessEqual(closes[j] * lots[j], 500.)
        issuers = {t.rstrip('P') if t in ('RTKMP', 'SBERP', 'SNGSP', 'TATNP') else t for t in chosen}
        self.assertEqual(len(issuers), len(chosen))

    def test_cash_above_five_percent_is_sent_to_stocks(self):
        current = np.r_[np.full(12, .9 / 12), 0.]
        proposal = np.r_[np.full(12, 1 / 12), 0.]
        target, used = cash_guard_target(current, proposal, None, .10)
        self.assertTrue(used)
        self.assertGreater(target[:-1].sum(), current[:-1].sum())


@unittest.skipUnless(os.environ.get('VKR_SLOW'), 'set VKR_SLOW=1 for the full replay (a few minutes)')
class ReproductionTests(unittest.TestCase):
    def test_published_2026_results_are_reproduced(self):
        from stock12.evaluate import replay
        from stock12.context import fold
        from stock12.panel import load_panel
        from stock12.policies import Prior
        from stock12.fund_parking_probe import fund_panel
        from stock12.replay_refinement import load_model
        from stock12.tools.constrained_daily_activity_v2 import replay as replay_daily
        from stock12.tools.constrained_daily_ensemble import MeanAction
        periodic = pd.read_csv(ROOT / 'results/12stock_periodic21_annual.csv')
        daily = pd.read_csv(ROOT / 'results/12stock_daily_annual.csv')
        p = load_panel()
        ctx = fold(p, 2026)
        _, m = replay(p, 2026, ctx, Prior('sac', 2026), 'periodic21', None, .0005, True, None)
        want = periodic[(periodic.algorithm == 'sac') & (periodic.strategy == 'periodic21') & (periodic.year == 2026) & (periodic.scenario == 'base')]
        self.assertAlmostEqual(m['total_return'], want.total_return.item(), places=12)
        pt = fund_panel(load_panel(), 'TGLD')
        ct = fold(pt, 2026)
        ensemble = MeanAction([load_model('sac', ROOT / f'models/daily_constrained_20261028/sac/seed{s}/trained.zip') for s in range(4)])
        _, m = replay_daily(pt, ct, Prior('sac', 2026), ensemble, 2026, .0005, 'sac', time.time() + 900)
        want = daily[(daily.algorithm == 'sac') & (daily.variant == 'ensemble') & (daily.year == 2026) & (daily.scenario == 'base')]
        self.assertAlmostEqual(m['total_return'], want.total_return.item(), places=12)


if __name__ == '__main__':
    unittest.main()
