"""Isolated, offline candidate-history staging; never loads or modifies RL weights.

Prices are original nominal OHLC, not split adjusted. No forward/back filling,
dividend imputation or predecessor joining by price similarity is allowed here.
The output is an audit artifact, explicitly NOT an executable training panel.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T_PLUS = '2013-09-02'
REGULAR_T0 = {'EQBR', 'EQBS', 'EQNE', 'EQNL', 'EQLV'}
REGULAR_TPLUS = {'TQBR', 'TQBS', 'TQNE', 'TQNL', 'TQLV'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_tickers(scope):
    excluded = set(scope['excluded_tickers'])
    required = set(scope['required_candidate_coverage'])
    if required & excluded:
        raise ValueError('Required candidates conflict with explicit exclusions')
    candidates = list(dict.fromkeys(scope['review_candidate_tickers']))
    candidates = [t for t in candidates if t not in excluded]
    if required - set(candidates):
        raise ValueError('Required candidate coverage is incomplete')
    if set(scope['legacy_tickers']) & excluded:
        raise ValueError('Legacy universe conflicts with explicit exclusions')
    return candidates


def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def select_rows(rows, start=None):
    """Only regular cash boards in the appropriate settlement epoch; no OHLC repairs.

    Concurrent eligible boards: highest turnover, then board/code for stable ties.
    This is an explicit scenario, not proof of historical broker routing/lot sizes.
    """
    by_date, rejected = {}, {'outside_identity_epoch': 0, 'other_board_or_epoch': 0,
                             'missing_or_invalid_ohlc_value': 0, 'weekend': 0}
    from datetime import date
    for row in rows:
        day = row['TRADEDATE']
        if start and day < start:
            rejected['outside_identity_epoch'] += 1
            continue
        board = row['BOARDID']
        eligible = REGULAR_T0 if day < T_PLUS else REGULAR_TPLUS
        if board not in eligible:
            rejected['other_board_or_epoch'] += 1
            continue
        if date.fromisoformat(day).weekday() >= 5:
            rejected['weekend'] += 1
            continue
        if not all(positive(row.get(k)) for k in ('OPEN', 'CLOSE', 'VALUE')):
            rejected['missing_or_invalid_ohlc_value'] += 1
            continue
        key = (row['VALUE'], board, row['SECID'])
        if day not in by_date or key > by_date[day][0]:
            by_date[day] = (key, row)
    return [by_date[d][1] for d in sorted(by_date)], rejected


def price_moves(rows, splits):
    """Flag moves after explicitly recorded splits; never infer a new factor."""
    moves = []
    for before, after in zip(rows, rows[1:]):
        events = [s for s in splits if before['TRADEDATE'] < s['tradedate'] <= after['TRADEDATE']]
        factor = math.prod(s['new_per_old'] for s in events)
        ratio = after['CLOSE'] * factor / before['CLOSE']
        moves.append(dict(date=after['TRADEDATE'], previous_date=before['TRADEDATE'],
                          return_after_known_split=ratio-1, split_factor=factor,
                          unresolved_factor_gt_3_5=ratio > 3.5 or ratio < 1/3.5))
    return sorted(moves, key=lambda x: abs(x['return_after_known_split']), reverse=True)


def dividend_audit(payload, native_start):
    events = payload.get('dividends', [])
    findings = []
    for e in events:
        d = {k: (e.get(k) or '')[:10] for k in
             ('recordDate', 'paymentDate', 'lastBuyDate', 'declaredDate')}
        issues = []
        if d['declaredDate'] and d['lastBuyDate'] and d['declaredDate'] > d['lastBuyDate']:
            issues.append('declared_after_last_buy_not_a_safe_announcement_feature')
        if d['paymentDate'] and d['recordDate'] and d['paymentDate'] < d['recordDate']:
            issues.append('payment_before_record')
        if d['recordDate'] and d['lastBuyDate'] and d['lastBuyDate'] > d['recordDate']:
            issues.append('last_buy_after_record')
        if issues:
            findings.append(dict(**d, issues=issues))
    return dict(status='unverified_cashflows' if events else 'empty_response_not_confirmed_zero',
                events=len(events), native_epoch_record_events=sum(
                    bool(e.get('recordDate')) and e['recordDate'][:10] >= native_start for e in events),
                findings=findings, amounts_adjusted=False, announcement_features_allowed=False)


def build_audit(scope_path, review_path, raw, dividends, out):
    scope, review = read_json(scope_path), read_json(review_path)
    tickers = candidate_tickers(scope)
    raw, dividends, out = Path(raw), Path(dividends), Path(out)
    # A dedicated new directory prevents accidental overwrite of prior experiments.
    out = out.resolve()
    protected = [raw.resolve(), dividends.resolve(), (ROOT/'models').resolve(), (ROOT/'data/universe_panel_v2').resolve()]
    if any(out == p or out in p.parents or p in out.parents for p in protected):
        raise ValueError('Output must be separate from source data and production weights')
    if out.exists():
        raise FileExistsError('Choose a new output directory; existing audit is preserved')
    source_hashes = {}

    def tracked(path):
        source_hashes[str(Path(path).resolve())] = digest(path)
        return read_json(path)

    tracked(scope_path); tracked(review_path)
    source_hashes[str(Path(__file__).resolve())] = digest(__file__)
    raw_splits = tracked(raw/'splits.json')
    splits = [dict(secid=s['secid'], tradedate=s['tradedate'],
                   new_per_old=s['after']/s['before'], source='iss_splits.json') for s in raw_splits]
    splits += review['verified_split_additions']
    results, staged = [], {}
    for ticker in tickers:
        epoch = review['native_epochs'].get(ticker, {})
        rows = []
        alias = review.get('reviewed_ticker_aliases', {}).get(ticker)
        codes = epoch.get('codes', alias['codes'] if alias else [ticker])
        descriptions = {}
        for code in codes:
            desc = tracked(raw/'securities'/f'{code}.json')
            descriptions[code] = {r['name']: r['value'] for r in desc['description']}
            for path in sorted((raw/'history').glob(f'{code}__*.json')):
                rows.extend(tracked(path))
        if alias:
            identities = {(d.get('ISIN'), d.get('REGNUMBER')) for d in descriptions.values()}
            if len(identities) != 1 or any(not all(i) for i in identities):
                raise ValueError(f'Reviewed rename metadata no longer agrees for {ticker}')
        selected, rejected = select_rows(rows, epoch.get('from'))
        if not selected:
            raise ValueError(f'No native price rows for {ticker}')
        ticker_splits = [s for s in splits if s['secid'] in codes and
                         selected[0]['TRADEDATE'] < s['tradedate'] <= selected[-1]['TRADEDATE']]
        moves = price_moves(selected, ticker_splits)
        dp = dividends/f'{ticker}.json'
        div = tracked(dp) if dp.exists() else {}
        current = tracked(raw/'current'/f'{ticker}.json')
        lots = sorted({r['LOTSIZE'] for r in current if r.get('BOARDID') == 'TQBR' and positive(r.get('LOTSIZE'))})
        staged[ticker] = selected
        results.append(dict(ticker=ticker, current_isin=descriptions[ticker].get('ISIN'),
                            identity_boundary=epoch or None, reviewed_alias=alias, source_codes=codes,
                            pending_aliases=review.get('pending_aliases', {}).get(ticker),
                            first=selected[0]['TRADEDATE'], last=selected[-1]['TRADEDATE'],
                            rows=len(selected), current_lots=lots, historical_lots_verified=False,
                            boards=sorted({r['BOARDID'] for r in selected}), rejected=rejected,
                            splits=ticker_splits, unresolved_large_moves=[m for m in moves if m['unresolved_factor_gt_3_5']],
                            largest_moves=moves[:5], dividends=dividend_audit(div, selected[0]['TRADEDATE'])))
    report = dict(status='audit_only_not_training_ready', candidates=tickers,
                  excluded=scope['excluded_tickers'], legacy_tickers=scope['legacy_tickers'],
                  proposed_universe=list(dict.fromkeys(scope['legacy_tickers']+tickers)),
                  prices='raw_nominal_execution_quotes_no_fill_no_split_adjustment',
                  board_rule='T0 before 2013-09-02; T+ after; weekdays; max turnover among allowed boards',
                  limitations=review['limitations'], historical_lots_verified=False,
                  dividend_cashflows_verified=False, source_panel_changed=False,
                  production_weights_changed=False, results=results)
    out.mkdir(parents=True)
    (out/'histories').mkdir()
    columns = ['TRADEDATE', 'SECID', 'BOARDID', 'OPEN', 'CLOSE', 'VALUE', 'NUMTRADES', 'VOLUME']
    for ticker, rows in staged.items():
        with (out/'histories'/f'{ticker}.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with (out/'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['ticker', 'current_isin', 'first', 'last', 'rows', 'current_lots',
                                         'splits', 'unresolved_large_moves', 'dividend_events', 'dividend_date_findings'])
        w.writeheader()
        for r in results:
            w.writerow({**{k:r[k] for k in ['ticker','current_isin','first','last','rows']},
                        'current_lots':str(r['current_lots']), 'splits':len(r['splits']),
                        'unresolved_large_moves':len(r['unresolved_large_moves']),
                        'dividend_events':r['dividends']['events'],
                        'dividend_date_findings':len(r['dividends']['findings'])})
    for path, value in [('report.json', report), ('source_manifest.json', source_hashes)]:
        (out/path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', type=Path, default=ROOT/'prompts/expanded_working_universe_20261102.json')
    p.add_argument('--review', type=Path, default=ROOT/'prompts/candidate_history_review_20261102.json')
    p.add_argument('--raw', type=Path, default=ROOT/'data/moex_universe_raw')
    p.add_argument('--dividends', type=Path, default=ROOT/'data/tapi_dividends')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = build_audit(a.scope, a.review, a.raw, a.dividends, a.out)
    print(json.dumps(dict(status=report['status'], candidates=len(report['candidates']),
                          proposed_universe=len(report['proposed_universe']), out=str(a.out)), ensure_ascii=False))


if __name__ == '__main__':
    main()
