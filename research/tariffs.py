"""Рублёвые расходы тарифа «Трейдер» (Т-ТРЕЙД-260522) для одного брокерского счёта.

Ставки из PDF пользователя; это сценарий с этим тарифом на всём историческом
периоде, а не восстановление меняющихся исторических тарифов брокера.

Плата за обслуживание одна на инвестора и делится между всеми его счетами-
стратегиями: моделируемый счёт несёт долю 1/SHARED_ACCOUNTS платы, а пороги
льгот (активы и оборот) сравниваются с той же долей порогов. Это приближение:
считается, что счета сопоставимы по размеру и торгуют в каждом месяце.

Это описание прежнего BillingAccount. Для нового сравнения расширенных
агентов research.trader_expansion.account.SharedSubscription учитывает
явно согласованные 390/10 = 39 руб./месяц даже без сделок, без льгот каждого
отдельного счёта. Старые журналы и модели не пересчитываются автоматически.
"""
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from decimal import Decimal,ROUND_HALF_UP
import math
TRADER_STOCK_RATE = 0.0005
TRADER_MONTHLY_FEE = 390.0
SHARED_ACCOUNTS = 10


def trade_commission_rub(notional: float, rate: float = 0.0005) -> float:
    if notional <= 1e-9 or rate == 0:
        return 0.0
    return max(0.01, float((Decimal(str(notional)) * Decimal(str(rate))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)))


def affordable_lots(cash: float, price: float, lot: float, rate: float) -> float:
    """Maximum whole-lot quantity including the actual rounded commission."""
    if cash <= 0 or price <= 0 or lot <= 0:
        return 0.
    low, high = 0, max(0, math.floor(cash / (price * lot)))
    while low < high:
        mid = (low + high + 1) // 2
        nominal = mid * lot * price
        if nominal + trade_commission_rub(nominal, rate) <= cash + 1e-10:
            low = mid
        else:
            high = mid - 1
    return low * lot


def overnight_fee_rub(notional: float) -> float:
    """Плата за один календарный день переноса непокрытой позиции."""
    for ceiling, fee in ((5000, 0), (50000, 40), (100000, 75), (250000, 180),
                         (500000, 350), (1000000, 700), (2500000, 1750),
                         (5000000, 3500), (10000000, 6900)):
        if notional <= ceiling + 1e-8:
            return float(fee)
    rate = 0.00068 if notional <= 25000000 else 0.00065 if notional <= 50000000 else 0.00057
    return trade_commission_rub(notional, rate)


@dataclass
class BillingAccount:
    """Месяцы от даты подключения; льготы проверяются за предыдущий период.

    При reset счёт новый, других счетов нет; дата подключения равна первой
    дате эпизода. Между котировками стоимость для льготы считается неизменной.
    """
    anchor: date
    initial_assets: float
    monthly_fee: float = 390.0
    share: float = 1.0  # доля общей платы инвестора, приходящаяся на этот счёт

    def __post_init__(self):
        self.period = 0
        self.min_assets = self.initial_assets
        self.turnover = 0.0
        self.previous_min_assets = self.previous_turnover = 0.0
        self.service_paid = False

    def _period_start(self, number: int) -> date:
        year, month0 = divmod(self.anchor.year * 12 + self.anchor.month - 1 + number, 12)
        month = month0 + 1
        return date(year, month, min(self.anchor.day, monthrange(year, month)[1]))

    def observe(self, day: date, assets: float):
        if day < self._period_start(self.period):
            raise ValueError("дата счёта не может двигаться назад")
        while day >= self._period_start(self.period + 1):
            self.previous_min_assets, self.previous_turnover = self.min_assets, self.turnover
            self.period += 1
            self.min_assets, self.turnover, self.service_paid = assets, 0.0, False
        self.min_assets = min(self.min_assets, assets)

    @property
    def due(self) -> float:
        if self.service_paid or (self.period > 0 and
                               (self.previous_min_assets >= 1500000 * self.share
                                or self.previous_turnover >= 5000000 * self.share)):
            return 0.0
        return round(self.monthly_fee * self.share, 2)

    def charge_service(self) -> float:
        fee = self.due
        self.service_paid = True
        return fee
