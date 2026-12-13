import unittest
from decimal import Decimal

from research.universe.corporate_audit import (
    exact_lot, frozen_receivable, lot_index, reconcile_dividend,
)


def observation(day='2025-03-03', session='2025-03-03', isin='RU1', lot='10'):
    return dict(secid='SBER',tradedate=day,trade_session_date=session,isin=isin,
                lot_size=lot,currency='RUB')


def event(ticker='T',day='2024-11-25',amount='92.5',**kw):
    return dict(ticker=ticker,record_date=day,amount=amount,period='test',record_verified=True,**kw)


def broker(units='9',nano=250000000,**kw):
    return dict(dividendNet=dict(units=units,nano=nano,currency='rub'),**kw)


class CorporateAuditTests(unittest.TestCase):
    def test_no_lot_fill_from_neighbor_or_wrong_isin(self):
        idx=lot_index([observation()])
        self.assertEqual(exact_lot(idx,'SBER','2025-03-03','RU1'),(10,'exact_exchange_date_and_isin'))
        self.assertEqual(exact_lot(idx,'SBER','2025-03-04','RU1'),(None,'no_dated_record'))
        self.assertEqual(exact_lot(idx,'SBER','2025-03-03','OLD'),(None,'isin_mismatch'))

    def test_weekend_record_does_not_establish_monday_lot(self):
        idx=lot_index([observation(day='2025-03-01',session='2025-03-03')])
        self.assertEqual(exact_lot(idx,'SBER','2025-03-03','RU1'),(None,'no_dated_record'))
        self.assertEqual(exact_lot(idx,'SBER','2025-03-01','RU1'),(None,'calendar_and_trading_day_differ'))

    def test_conflicts_fail_closed_but_consistent_duplicates_are_valid(self):
        self.assertEqual(exact_lot(lot_index([observation(),observation()]),'SBER','2025-03-03','RU1')[0],10)
        idx=lot_index([observation(),observation(lot='1')])
        self.assertEqual(exact_lot(idx,'SBER','2025-03-03','RU1'),(None,'conflicting_exchange_records'))
        with self.assertRaises(ValueError):lot_index([observation(lot='NaN')])

    def test_pre_split_t_amount_and_nominal_entitlement(self):
        splits=[dict(tradedate='2026-04-17',new_per_old=10)]
        result=reconcile_dividend(event(),broker(),splits)
        self.assertEqual(result['nominal_rub_per_share'],'92.5')
        self.assertEqual(result['amount_status'],'broker_in_future_split_units')
        nominal=frozen_receivable(10,result['nominal_rub_per_share'])
        adjusted=frozen_receivable(100,result['broker_amount'])
        self.assertEqual(nominal,Decimal('925'))
        self.assertEqual(nominal,adjusted)
        self.assertNotEqual(nominal,frozen_receivable(100,result['nominal_rub_per_share']))

    def test_post_split_no_double_rescale_or_guessed_factor(self):
        result=reconcile_dividend(event(day='2026-05-25',amount='4.5'),broker(units='4',nano=500000000),
                                  [dict(tradedate='2026-04-17',new_per_old=10)])
        self.assertEqual(result['amount_status'],'same_nominal_amount')
        unknown=reconcile_dividend(event(),broker(),[])
        self.assertEqual(unknown['amount_status'],'amount_conflict')

    def test_precision_uses_primary_amount_without_yield_heuristic(self):
        result=reconcile_dividend(event(ticker='OZPH',day='2025-10-06',amount='0.236289247614911'),
                                  broker(units='0',nano=240000000),[])
        self.assertEqual(result['amount_status'],'broker_amount_rounded_to_kopeck')
        self.assertEqual(result['nominal_rub_per_share'],'0.236289247614911')

    def test_payment_deadline_does_not_overwrite_broker_receipt(self):
        result=reconcile_dividend(event(ticker='MDMG',amount='141',payment_reference='2024-07-02'),
                                  broker(units='141',nano=0,paymentDate='2024-07-01T00:00:00Z'),[])
        self.assertTrue(result['payment_dates_differ'])
        self.assertEqual(result['primary_payment_reference_kind'],'deadline')
        self.assertEqual(result['broker_payment_date'],'2024-07-01')
        self.assertFalse(result['intraday_information_timestamp_verified'])
        unspecified=reconcile_dividend(event(ticker='MDMG',amount='38'),broker(units='38',nano=0),[])
        self.assertEqual(unspecified['primary_payment_reference_kind'],'not_provided')


if __name__=='__main__':unittest.main()
