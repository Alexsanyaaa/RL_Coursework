"""Read-only T-Invest ETF discovery; never accesses accounts or order services."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
import ssl
from pathlib import Path
import urllib.error
import urllib.request

from .panel import ROOT
from .io import atomic_json
from .checksum import sha256


ENDPOINT = 'https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.InstrumentsService/Etfs'
SHORTLIST = [
    ('TMON', 'Денежный рынок', 'cash_parking', 'zero_publicly_confirmed'),
    ('TSAV', 'Накопительный', 'money_market_and_bonds', 'zero_publicly_confirmed'),
    ('TRUR', 'Вечный портфель RUB', 'mixed_asset', 'first15_orders_per_day_then_tariff'),
    ('TMOS', 'Крупнейшие компании РФ', 'equity_benchmark', 'first15_orders_per_day_then_tariff'),
    ('TGLD', 'Золото', 'gold', 'first15_orders_per_day_then_tariff'),
    ('TBRU', 'Российские облигации', 'credit_bonds', 'verify_individual_tariff'),
    ('TOFZ', 'Т-Капитал ОФЗ', 'government_bonds', 'verify_individual_tariff'),
    ('TPAY', 'Пассивный доход', 'distributing_fund', 'verify_individual_tariff'),
    ('TLCB', 'Локальные валютные облигации', 'currency_bonds', 'verify_individual_tariff'),
    ('TDIV', 'Дивидендные акции', 'equity', 'verify_individual_tariff'),
    ('TRND', 'Трендовые акции', 'equity', 'verify_individual_tariff'),
]


def tls_context(ca_file=None):
    # Public CA from the handoff, used only by this client; no OS trust changes.
    path = Path(ca_file) if ca_file else ROOT/'server_snapshot/live/certs/russian_trusted_root_ca_pem.crt'
    return ssl.create_default_context(cafile=str(path) if path.is_file() else None)


def local_token(env_file=None):
    value = os.environ.get('INVEST_TOKEN', '').strip()
    if value:
        return value
    path = Path(env_file) if env_file else ROOT / '.env'
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            key, sep, value = line.strip().partition('=')
            if sep and key.strip() == 'INVEST_TOKEN':
                return value.strip().strip('\"\'')
    return ''


def catalog_rows(instruments=None):
    rows = []
    for ticker, name, role, fee in SHORTLIST:
        matches = [] if instruments is None else [x for x in instruments
            if x.get('ticker', '').rstrip('@') == ticker]
        for instrument in matches or [{}]:
            flags = ['apiTradeAvailableFlag', 'buyAvailableFlag', 'sellAvailableFlag',
                     'forQualInvestorFlag', 'blockedTcaFlag']
            row = dict(symbol=ticker, name=name, research_role=role, brokerage_fee_policy=fee,
                       api_checked=instruments is not None, found=bool(matches) if instruments is not None else None)
            row.update({key: instrument.get(key) for key in
                ['ticker', 'classCode', 'uid', 'isin', 'lot', 'currency', 'exchange',
                 'first1dayCandleDate', 'requiredTests', *flags]})
            row['catalog_candidate'] = bool(instrument and
                all(instrument.get(key) is True for key in flags[:3]) and
                instrument.get('forQualInvestorFlag') is False and
                instrument.get('blockedTcaFlag') is False and instrument.get('currency') == 'rub') if instrument else None
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fetch', action='store_true', help='Read ETF catalog using local INVEST_TOKEN, no orders')
    parser.add_argument('--env-file', type=Path, help='Explicit local credential file; contents are never saved')
    parser.add_argument('--ca-file', type=Path, help='Public CA certificate; TLS verification is always enabled')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    instruments = None
    status = 'public_shortlist_only'
    token = local_token(args.env_file) if args.fetch else ''
    if args.fetch and not token:
        status = 'not_queried_missing_local_token'
    elif args.fetch:
        request = urllib.request.Request(ENDPOINT,
            data=json.dumps({'instrumentStatus': 'INSTRUMENT_STATUS_ALL'}).encode(),
            headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=30, context=tls_context(args.ca_file)) as response:
                instruments = json.load(response)['instruments']
            status = 'catalog_read'
        except urllib.error.HTTPError as error:
            # Do not emit headers, response bodies, request objects or secrets.
            status = f'http_error_{error.code}'
        except (OSError, ValueError, KeyError) as error:
            status = 'catalog_request_failed_'+type(error).__name__
    rows = catalog_rows(instruments)
    args.out.mkdir(parents=True)
    with (args.out/'funds.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(args.out/'manifest.json', dict(status=status,
        code_sha256=sha256(Path(__file__)),
        checked_at_utc=datetime.now(timezone.utc).isoformat(), endpoint=ENDPOINT,
        sources=['https://developer.tbank.ru/invest/api/instruments-service-etfs',
                 'https://www.tbank.ru/invest/help/services/capital/about/how-to-invest/',
                 'https://www.tbank.ru/invest/etfs/TSAV/'],
        accounts_accessed=False, orders_sent=False, server_accessed=False,
        note='Catalog flags are not account-specific permission, current session status, '
             'liquidity or historical availability. Fee schedule needs separate verification. '
             'Do not backfill prices across venues or infer zero sandbox commissions.'))
    print(status)


if __name__ == '__main__':
    main()
