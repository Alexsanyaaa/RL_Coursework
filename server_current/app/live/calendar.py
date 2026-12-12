"""Broker calendar gate; UTC timestamps, Moscow dates, no holiday fallback trades."""
from datetime import datetime, timedelta, timezone
from live.api import ApiError
from live.feed import MSK


def is_open(api, store, now):
    today=now.astimezone(MSK).date()
    cached=store.get('trading_calendar')
    if (not cached or cached['date']!=today.isoformat() or
            (now-datetime.fromisoformat(cached['fetched_at'])).total_seconds()>=3600):
        # Schedule dates are UTC calendar dates, not Moscow midnight instants.
        # Moscow midnight is 21:00 UTC on yesterday's date, which the API rejects
        # with 30003 (`from` can't be less than the current date).
        first=datetime.combine(today,datetime.min.time(),timezone.utc)
        response=api.call('InstrumentsService','TradingSchedules',dict(exchange='MOEX',
            **{'from':first.isoformat(),'to':(first+timedelta(days=1)).isoformat()}))
        matches=[d for exchange in response.get('exchanges',[]) if exchange.get('exchange')=='MOEX'
                 for d in exchange.get('days',[]) if d.get('date','')[:10]==today.isoformat()]
        if len(matches)!=1: raise ApiError('Нет однозначного расписания основной сессии MOEX')
        cached=dict(date=today.isoformat(),fetched_at=now.isoformat(),day=matches[0])
        store.set('trading_calendar',cached)
    day=cached['day']
    if not day.get('isTradingDay'): return False
    try:
        start=datetime.fromisoformat(day['startTime'].replace('Z','+00:00'))
        end=datetime.fromisoformat(day.get('closingAuctionStartTime',day['endTime']).replace('Z','+00:00'))
        if day.get('openingAuctionEndTime'):
            start=max(start,datetime.fromisoformat(day['openingAuctionEndTime'].replace('Z','+00:00')))
    except (KeyError,ValueError,TypeError):
        raise ApiError('Неполное расписание MOEX; заявки отложены') from None
    return start<=now<end
