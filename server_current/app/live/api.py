from decimal import Decimal, ROUND_DOWN
import hashlib
import os
import time
from pathlib import Path

import certifi
from dotenv import load_dotenv
import requests

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = 'https://sandbox-invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.'
ALLOWED = {
    'SandboxService': {'GetSandboxAccounts', 'OpenSandboxAccount', 'SandboxPayIn',
        'CloseSandboxAccount',
        'GetSandboxPortfolio', 'GetSandboxPositions', 'GetSandboxOrders', 'PostSandboxOrder',
        'GetSandboxOrderState', 'CancelSandboxOrder'},
    'InstrumentsService': {'GetInstrumentBy', 'GetDividends', 'TradingSchedules'},
    'MarketDataService': {'GetLastPrices', 'GetTradingStatuses', 'GetOrderBook', 'GetCandles'},
}


class ApiError(RuntimeError):
    def __init__(self,message,http_status=None):
        super().__init__(message); self.http_status=http_status


def value(obj):
    return Decimal(str(obj.get('units', '0')))+Decimal(str(obj.get('nano', 0)))/Decimal(10**9)


def quotation(amount, currency=None):
    amount = Decimal(str(amount)); units = int(amount.to_integral_value(rounding=ROUND_DOWN))
    result = {'units': str(units), 'nano': int((amount-units)*10**9)}
    if currency:
        result['currency'] = currency
    return result


def verified_session():
    session = requests.Session()
    certificates = Path(__file__).parent/'certs'
    root = certificates/'russian_trusted_root_ca_pem.crt'
    if not root.exists():
        raise ApiError('Отсутствует комплект сертификатов live/certs; проверка TLS не отключается')
    manifest = __import__('json').loads((certificates/'sources.json').read_text(encoding='utf-8'))
    bundle = certifi.contents()
    for filename, record in manifest.items():
        path = certificates/filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ApiError('Изменён сертификат подключения')
        bundle += '\n'+path.read_text(encoding='ascii')
    cache = Path(os.environ.get('VKR_RUNTIME_CACHE',ROOT/'runtime_sandbox')); cache.mkdir(parents=True,exist_ok=True)
    path = cache/'api_trusted_roots.pem'
    if not path.exists() or path.read_text(encoding='ascii') != bundle:
        from common.artifacts import atomic_json
        import tempfile
        fd, name = tempfile.mkstemp(dir=cache, suffix='.pem')
        try:
            with os.fdopen(fd, 'w', encoding='ascii') as stream:
                stream.write(bundle)
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    session.verify = str(path)
    return session


class SandboxAPI:
    def __init__(self, session=None, token=None):
        load_dotenv(ROOT/'.env')
        self._token = token if token is not None else os.environ.get('INVEST_TOKEN', '').strip()
        if not self._token:
            raise ApiError('Добавьте INVEST_TOKEN в pythonchik/.env')
        self.session = session or verified_session()
        self._next_request = 0.

    def __repr__(self):
        return 'SandboxAPI(endpoint=sandbox-invest-public-api.tbank.ru)'

    def call(self, service, method, payload=None):
        if service not in ALLOWED or method not in ALLOWED[service]:
            raise ApiError('Этот метод не разрешён модулем песочницы')
        # Smooth bursts across all accounts; never automatically retry mutations.
        delay = self._next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next_request = time.monotonic() + .5
        try:
            r = self.session.post(ENDPOINT+service+'/'+method, json=payload or {},
                headers={'Authorization': 'Bearer '+self._token, 'x-app-name': 'vkr.sac.forward'},
                timeout=(10, 20), allow_redirects=False)
        except requests.RequestException as exc:
            # No automatic mutation retries: caller reconciles persisted intent.
            raise ApiError('T-Invest: '+type(exc).__name__+'; результат запроса следует сверить') from None
        if r.status_code != 200:
            try:
                code = str(r.json().get('code', 'unknown'))[:20]
            except ValueError:
                code = 'non-JSON'
            raise ApiError(f'T-Invest {service}/{method}: HTTP {r.status_code}, code {code}',r.status_code)
        try:
            return r.json()
        except ValueError:
            raise ApiError('T-Invest: некорректный JSON; результат следует сверить') from None

    def sandbox(self, method, **payload):
        return self.call('SandboxService', method, payload)

    def instrument(self, ticker):
        obj = self.call('InstrumentsService', 'GetInstrumentBy',
            {'idType': 'INSTRUMENT_ID_TYPE_TICKER', 'classCode': 'TQTF' if ticker=='LQDT' else 'TQBR', 'id': ticker})['instrument']
        if obj.get('ticker') != ticker or obj.get('currency','').lower() != 'rub' or int(obj.get('lot', 0)) <= 0:
            raise ApiError('Неподходящий инструмент '+ticker)
        return obj
