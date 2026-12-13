"""Reconcile exact dated lots and primary nominal dividends without changing panels.

Unknown lots are never inferred from current metadata or adjacent days. Primary
payment references remain distinct from individual brokerage cash receipts.
"""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

from .history_audit import ROOT, candidate_tickers, digest, read_json, select_rows


def money(value):
    return Decimal(str(value.get('units') or 0)) + Decimal(str(value.get('nano') or 0))/Decimal(10**9)


def lot_index(rows):
    index=defaultdict(list)
    for row in rows:
        lot=Decimal(str(row['lot_size']))
        if not lot.is_finite() or lot <= 0 or lot != lot.to_integral_value():
            raise ValueError('Invalid official lot')
        if row.get('currency') != 'RUB':
            continue
        index[row['secid'],row['tradedate']].append(row)
    return index


def exact_lot(index, secid, day, isin):
    rows=index.get((secid,day),[])
    if not rows:return None,'no_dated_record'
    rows=[r for r in rows if r['isin']==isin]
    if not rows:return None,'isin_mismatch'
    # Do not substitute a Saturday record for a missing Monday record.
    rows=[r for r in rows if not r.get('trade_session_date') or r['trade_session_date']==day]
    if not rows:return None,'calendar_and_trading_day_differ'
    lots={int(Decimal(str(r['lot_size']))) for r in rows}
    if len(lots)!=1:return None,'conflicting_exchange_records'
    return next(iter(lots)),'exact_exchange_date_and_isin'


def reconcile_dividend(primary, broker, splits):
    expected=Decimal(primary['amount'])
    if not expected.is_finite() or expected <= 0:raise ValueError('Invalid primary amount')
    raw=money(broker.get('dividendNet',{}))
    currency=(broker.get('dividendNet',{}).get('currency') or '').upper()
    factor=Decimal(1)
    for s in splits:
        if s['tradedate']>primary['record_date']:
            factor*=Decimal(str(s['new_per_old']))
    if currency not in ('RUB','RUR','SUR'):status='currency_unresolved'
    elif raw==expected:status='same_nominal_amount'
    elif factor!=1 and raw*factor==expected:status='broker_in_future_split_units'
    elif raw==expected.quantize(Decimal('.01'),rounding=ROUND_HALF_UP):status='broker_amount_rounded_to_kopeck'
    else:status='amount_conflict'
    ref=primary.get('payment_reference','')
    payment=(broker.get('paymentDate') or '')[:10]
    return dict(ticker=primary['ticker'],record_date=primary['record_date'],period=primary['period'],
                nominal_rub_per_share=str(expected),broker_amount=str(raw),amount_status=status,
                primary_amount_precision=primary.get('amount_precision','published_nominal'),
                primary_record_date_verified=primary['record_verified'],
                primary_announced_date=primary.get('announced',''),
                broker_declared_date=(broker.get('declaredDate') or '')[:10],
                primary_last_buy=primary.get('last_buy',''),broker_last_buy=(broker.get('lastBuyDate') or '')[:10],
                primary_ex_date=primary.get('ex_date',''),broker_payment_date=payment,
                primary_payment_reference=ref,
                primary_payment_reference_kind=('not_provided' if not ref else 'deadline' if primary['ticker']=='MDMG' else
                                                'issuer_table_date_not_individual_receipt'),
                payment_dates_differ=bool(ref and payment and ref!=payment),
                intraday_information_timestamp_verified=False,
                source_key=primary['ticker'],additional_source_key=primary.get('additional_source_key'))


def frozen_receivable(entitled_nominal_shares, nominal_per_share):
    """Cash entitlement is fixed in the event's nominal share units, not paid on future holdings."""
    quantity=Decimal(str(entitled_nominal_shares));amount=Decimal(str(nominal_per_share))
    if not quantity.is_finite() or not amount.is_finite() or quantity<0 or amount<0:
        raise ValueError('Invalid dividend entitlement')
    return quantity*amount


def build(history, archives, review, dividends, scope, out):
    history,review,dividends,scope,out=map(Path,(history,review,dividends,scope,out))
    if out.exists():raise FileExistsError('Choose a new audit output directory')
    source_hashes={}

    def checked(path,expected=None):
        value=digest(path)
        if expected and value!=expected:raise ValueError('Evidence hash changed: '+str(path))
        source_hashes[str(path.resolve())]=value

    for p in (history/'report.json',history/'source_manifest.json',review,scope,Path(__file__)):
        checked(p)
    for p,sha in read_json(history/'source_manifest.json').items():checked(Path(p),sha)
    hr=read_json(history/'report.json'); policy=read_json(scope)
    if hr['candidates']!=candidate_tickers(policy):raise ValueError('Candidate scope changed since price audit')
    for primary_folder in (ROOT/'data/candidate_primary_20261102', ROOT/'data/candidate_primary_followup_20261102'):
        if (primary_folder/'manifest.json').exists():
            checked(primary_folder/'manifest.json')
            for filename,sha in read_json(primary_folder/'manifest.json')['files'].items():
                checked(primary_folder/filename,sha)
    conversion_path=ROOT/'prompts/candidate_conversion_review_20261102.json';checked(conversion_path)
    conversions=read_json(conversion_path);transition_observations=[]
    current={r['ticker']:r for r in hr['results']}
    for event in conversions['transitions']:
        security=current[event['ticker']];boundary=security['identity_boundary']['from'];prior=[]
        for code in event['predecessor_codes']:
            for path in sorted((ROOT/'data/moex_universe_raw/history').glob(code+'__*.json')):
                checked(path);prior+=read_json(path)
        prior,_=select_rows([r for r in prior if r['TRADEDATE']<boundary])
        last=prior[-1]['TRADEDATE'] if prior else None
        gap=None
        if last:
            from datetime import date
            gap=(date.fromisoformat(security['first'])-date.fromisoformat(last)).days
        transition_observations.append(dict(**event,last_observed_predecessor_trade=last,
                                            first_observed_current_share_trade=security['first'],
                                            gap_calendar_days=gap,positions_carried=False))
    observations=[];archive_meta=[]
    for folder in map(Path,archives):
        checked(folder/'manifest.json');meta=read_json(folder/'manifest.json')
        checked(folder/'selected.csv',meta['selected_sha256'])
        for month in meta['months']:
            payload=folder/'archives'/(month['month']+'.xml.zip')
            if month['status']=='downloaded' and meta.get('raw_archives_retained'):
                checked(payload,month['archive_sha256'])
        with (folder/'selected.csv').open(encoding='utf8',newline='') as f:observations+=list(csv.DictReader(f))
        archive_meta.append(dict(folder=str(folder),months=meta['months']))
    index=lot_index(observations)
    dated_lots=[];lot_summary=[]
    for security in hr['results']:
        p=history/'histories'/(security['ticker']+'.csv');checked(p)
        with p.open(encoding='utf8',newline='') as f:prices=list(csv.DictReader(f))
        matched=0;recent=0;recent_matched=0;missing=[];states=defaultdict(int)
        for r in prices:
            day=r['TRADEDATE'];lot,state=exact_lot(index,r['SECID'],day,security['current_isin'])
            states[state]+=1;matched+=int(lot is not None)
            if day>='2025-01-01':
                recent+=1;recent_matched+=int(lot is not None)
                if lot is None:missing.append(day)
            dated_lots.append(dict(ticker=security['ticker'],date=day,source_code=r['SECID'],
                                   isin=security['current_isin'],lot='' if lot is None else lot,status=state))
        lot_summary.append(dict(ticker=security['ticker'],total_price_rows=len(prices),exact_lot_rows=matched,
                                price_rows_2025_on=recent,exact_lot_rows_2025_on=recent_matched,
                                missing_2025_on=missing,status_counts=dict(states)))
    primary=read_json(review);by_ticker=defaultdict(list)
    for e in primary['events']:
        if e['ticker'] not in hr['candidates']:raise ValueError('Primary event is outside allowed candidates')
        by_ticker[e['ticker']].append(e)
    reconciled=[];unreviewed=[];missing_primary=[];empty=[]
    for security in hr['results']:
        ticker=security['ticker'];p=dividends/(ticker+'.json');checked(p)
        rows=read_json(p).get('dividends',[])
        rows=[e for e in rows if (e.get('recordDate') or '')[:10]>=security['first']]
        if not rows:empty.append(ticker)
        for e in by_ticker[ticker]:
            matches=[b for b in rows if (b.get('recordDate') or '')[:10]==e['record_date']]
            if len(matches)>1:raise ValueError('Ambiguous broker dividend')
            if not matches:missing_primary.append(e);continue
            reconciled.append(reconcile_dividend(e,matches[0],security['splits']))
        reviewed_dates={e['record_date'] for e in by_ticker[ticker]}
        for b in rows:
            if b['recordDate'][:10] not in reviewed_dates:
                unreviewed.append(dict(ticker=ticker,record_date=b['recordDate'][:10],
                                       broker_amount=str(money(b.get('dividendNet',{})))))
    out.mkdir(parents=True)
    with (out/'dated_lots.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=['ticker','date','source_code','isin','lot','status']);w.writeheader();w.writerows(dated_lots)
    changes={}
    allowed=set(hr['proposed_universe'])
    for ticker in sorted(allowed):
        clean=[r for r in observations if r['secid']==ticker and
               (not r.get('trade_session_date') or r['trade_session_date']==r['tradedate'])]
        values=sorted({int(Decimal(r['lot_size'])) for r in clean})
        if len(values)>1:
            changes[ticker]={str(lot):dict(first=min(r['tradedate'] for r in clean if int(Decimal(r['lot_size']))==lot),
                                          last=max(r['tradedate'] for r in clean if int(Decimal(r['lot_size']))==lot)) for lot in values}
    statuses=defaultdict(int)
    for e in reconciled:statuses[e['amount_status']]+=1
    report=dict(status='partial_verified_evidence_not_training_panel',training_ready=False,
                source_panel_changed=False,production_weights_changed=False,
                lot_summary=lot_summary,lot_changes_observed=changes,
                calendar_trading_date_mismatch_records=sum(bool(r.get('trade_session_date')) and
                                                          r['trade_session_date']!=r['tradedate'] for r in observations),
                archive_sources=archive_meta,dividend_sources=primary['sources'],
                reconciled_dividends=reconciled,dividend_amount_status_counts=dict(statuses),
                primary_events_missing_in_broker=missing_primary,unreviewed_broker_dividends=unreviewed,
                empty_broker_responses_not_assumed_zero=empty,notes=primary['notes'],
                transition_observations=transition_observations,conversion_policy=conversions['implementation_policy'],
                limitations=['No inference or forward fill of missing lots',
                             'Primary reference/deadline and broker receipt dates are distinct',
                             'Unreviewed dividends, ex-dates and timestamps remain unresolved',
                             'Corporate conversion ledger remains separate; no position conversion performed'])
    for name,value in [('report.json',report),('source_manifest.json',source_hashes)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(exact_lot_rows=sum(x['exact_lot_rows'] for x in lot_summary),
                          price_rows=sum(x['total_price_rows'] for x in lot_summary),
                          dividend_amount_status_counts=dict(statuses),unreviewed_events=len(unreviewed))))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',type=Path,default=ROOT/'data/candidate_history_audit_20261102_v2')
    p.add_argument('--archives',type=Path,nargs='+',required=True)
    p.add_argument('--review',type=Path,default=ROOT/'prompts/candidate_dividend_review_20261102.json')
    p.add_argument('--dividends',type=Path,default=ROOT/'data/tapi_dividends')
    p.add_argument('--scope',type=Path,default=ROOT/'prompts/expanded_working_universe_20261102.json')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();build(a.history,a.archives,a.review,a.dividends,a.scope,a.out)
