"""Guard against ticker/identity leakage and false split/dividend corrections."""
import json

import unittest

from research.universe.history_audit import (
    ROOT, candidate_tickers, dividend_audit, price_moves, select_rows,
)


def row(day, code='TCSG', board='TQBR', close=100, value=1000, opening=100):
    return dict(TRADEDATE=day, SECID=code, BOARDID=board, OPEN=opening,
                CLOSE=close, VALUE=value)


def test_owner_exclusions_override_generic_candidate_list():
    scope = json.loads((ROOT/'prompts/expanded_working_universe_20261102.json').read_text(encoding='utf8'))
    scope['review_candidate_tickers'] += scope['excluded_tickers']
    selected = candidate_tickers(scope)
    assert not set(selected) & set(scope['excluded_tickers'])
    assert set(scope['required_candidate_coverage']) <= set(selected)
    scope['required_candidate_coverage']['MGNT'] = 'forbidden'
    with unittest.TestCase().assertRaises(ValueError):
        candidate_tickers(scope)


def test_same_ticker_does_not_reintroduce_dr_history():
    selected, rejected = select_rows([
        row('2024-03-15'), row('2024-03-18'), row('2024-11-27'),
        row('2024-11-28', code='T'), row('2024-11-29', code='T', opening=None),
    ], start='2024-03-18')
    assert [(r['TRADEDATE'], r['SECID']) for r in selected] == [
        ('2024-03-18', 'TCSG'), ('2024-11-27', 'TCSG'), ('2024-11-28', 'T')]
    assert rejected['outside_identity_epoch'] == 1
    assert rejected['missing_or_invalid_ohlc_value'] == 1


def test_regular_settlement_epoch_and_no_fabricated_gap_rows():
    selected, rejected = select_rows([
        row('2013-08-30', board='TQBR', value=99999), row('2013-08-30', board='EQBR'),
        row('2013-09-02', board='EQBR', value=99999), row('2013-09-02', board='TQBR'),
        row('2013-09-03', board='NONG', value=99999), row('2013-09-07'),
    ])
    assert [(r['TRADEDATE'], r['BOARDID']) for r in selected] == [
        ('2013-08-30', 'EQBR'), ('2013-09-02', 'TQBR')]
    assert rejected['other_board_or_epoch'] == 3
    assert rejected['weekend'] == 1


def test_split_ledger_never_guesses_a_factor_or_rewrites_prices():
    rows = [row('2024-04-05', close=10000), row('2024-04-08', close=101)]
    unknown = price_moves(rows, [])
    assert unknown[0]['unresolved_factor_gt_3_5']
    split = [dict(tradedate='2024-04-08', new_per_old=100)]
    known = price_moves(rows, split)
    unittest.TestCase().assertAlmostEqual(known[0]['return_after_known_split'], .01)
    assert not known[0]['unresolved_factor_gt_3_5']
    assert rows[0]['CLOSE'] == 10000


def test_dividend_metadata_is_not_invented_or_treated_as_zero():
    assert dividend_audit({}, '2024-01-01')['status'] == 'empty_response_not_confirmed_zero'
    payload = dict(dividends=[dict(recordDate='2024-06-20T00:00:00Z', lastBuyDate='2024-06-19T00:00:00Z',
                                   declaredDate='2024-06-21T00:00:00Z', paymentDate='2024-07-01T00:00:00Z')])
    result = dividend_audit(payload, '2024-01-01')
    assert result['native_epoch_record_events'] == 1
    assert result['findings'][0]['issues'] == ['declared_after_last_buy_not_a_safe_announcement_feature']
    assert result['announcement_features_allowed'] is False


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith('test_') and callable(fn))


if __name__ == '__main__':
    unittest.main()
