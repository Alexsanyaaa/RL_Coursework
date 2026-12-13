"""Рублёвые расходы тарифа Т-ТРЕЙД-260522 для одного брокерского счёта.

Ставки из PDF пользователя; это сценарий с этим тарифом на всём историческом
периоде, а не восстановление меняющихся исторических тарифов брокера.
"""
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP


def trade_commission_rub(notional: float, rate: float = 0.0005) -> float:
    if notional <= 1e-9 or rate == 0:
        return 0.0
    return max(0.01, float((Decimal(str(notional)) * Decimal(str(rate))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)))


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
                               (self.previous_min_assets >= 1500000 or self.previous_turnover >= 5000000)):
            return 0.0
        return self.monthly_fee

    def charge_service(self) -> float:
        fee = self.due
        self.service_paid = True
        return fee

