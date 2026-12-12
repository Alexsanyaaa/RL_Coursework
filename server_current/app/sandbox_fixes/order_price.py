"""Order execution value in sandbox responses (changed by the broker on 2026-11-09).

Up to 06.11.2026 the sandbox put the total value of the executed lots into executedOrderPrice (it always equalled
totalOrderAmount).  Since 09.11.2026, for instruments with lot > 1, it puts the price of ONE share there, while
totalOrderAmount is still the order total.  The unchanged ledger (live/store.py, Store.apply_order) books
executedOrderPrice as the trade value, so it must receive the total.

Each response is classified by its own fields:
    lot      = initialOrderPrice / (lotsRequested * initialSecurityPrice)   must be a whole number
    expected = lotsExecuted * lot * initialSecurityPrice                    value of the executed lots at the order price
    executedOrderPrice ~ expected              -> already the total, unchanged
    executedOrderPrice ~ initialSecurityPrice  -> price of one share, total = price * lotsExecuted * lot
    anything else                              -> ApiError: stop and show it instead of booking a wrong value
"""
from decimal import Decimal

from live.api import ApiError, quotation, value

TOLERANCE = Decimal('0.05')


def fix_execution(response):
    if not isinstance(response, dict):
        return response
    done = int(response.get('lotsExecuted') or 0)
    if done <= 0 or not response.get('executedOrderPrice'):
        return response
    price = value(response['executedOrderPrice'])
    unit = value(response.get('initialSecurityPrice') or {})
    initial = value(response.get('initialOrderPrice') or {})
    requested = int(response.get('lotsRequested') or 0)
    if unit <= 0 or initial <= 0 or requested <= 0:
        raise ApiError('Ответ брокера без цены инструмента: сумму исполнения не определить')
    ratio = initial / (requested * unit)
    lot = int(ratio.to_integral_value())
    if lot < 1 or abs(ratio - lot) > Decimal('0.01'):
        raise ApiError('Ответ брокера: не удаётся определить размер лота')
    expected = done * lot * unit
    if abs(price / expected - 1) <= TOLERANCE:
        return response
    if abs(price / unit - 1) <= TOLERANCE:
        currency = (response['executedOrderPrice'] or {}).get('currency', 'rub')
        return dict(response, executedOrderPrice=quotation(price * done * lot, currency))
    raise ApiError('Неизвестный формат цены исполнения в ответе брокера')
