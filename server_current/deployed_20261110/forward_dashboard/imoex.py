"""Read-only IMOEX price-index comparison using MOEX ISS data."""
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from threading import Lock
from time import monotonic
_session=None


def _iss():
    """MOEX ISS presents a certificate of the Russian Trusted CA (since 11.2026): use the same verified
    session as the trading engines (certifi + live/certs), never disable TLS verification."""
    global _session
    if _session is None:
        from live.api import verified_session
        _session=verified_session()
    return _session

CURRENT='https://iss.moex.com/iss/engines/stock/markets/index/boards/SNDX/securities/IMOEX.json'
HISTORY='https://iss.moex.com/iss/history/engines/stock/markets/index/boards/SNDX/securities/IMOEX.json'
CANDLES='https://iss.moex.com/iss/engines/stock/markets/index/boards/SNDX/securities/IMOEX/candles.json'
PERIODIC={'sac_primary','ppo_reference','td3_reference'}
_reset_values={}
_lock=Lock();_cache={'at':0.,'start':None,'data':None}

def rows(block):return [dict(zip(block['columns'],row)) for row in block['data']]

def minute(timestamp,field):
    end=(datetime.fromisoformat(timestamp)+timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S')
    r=_iss().get(CANDLES,params={'from':timestamp,'till':end,'interval':1,'iss.meta':'off'},timeout=(3,5));r.raise_for_status()
    found=[x for x in rows(r.json()['candles']) if x['begin']==timestamp and x.get(field) is not None]
    return float(found[0][field]) if len(found)==1 else None

def fetch(start):
    items=[]
    for offset in range(0,4000,100):
        history=_iss().get(HISTORY,params={'from':start,'start':offset,'iss.meta':'off','iss.only':'history'},timeout=(3,5));history.raise_for_status()
        page=rows(history.json()['history']);items.extend(page)
        if len(page)<100:break
    else:raise ValueError('IMOEX history exceeded bound')
    history_rows=sorted([dict(date=x['TRADEDATE'],close=float(x['CLOSE'])) for x in items if x['SECID']=='IMOEX' and x['BOARDID']=='SNDX' and str(x['TRADINGSESSION'])=='3' and x['CLOSE'] and x['CLOSE']>0],key=lambda x:x['date'])
    if not history_rows or len({x['date'] for x in history_rows})!=len(history_rows):raise ValueError('Incomplete IMOEX daily history')
    current=_iss().get(CURRENT,params={'iss.meta':'off','iss.only':'marketdata'},timeout=(3,5));current.raise_for_status();valid=[x for x in rows(current.json()['marketdata']) if x['SECID']=='IMOEX' and x['BOARDID']=='SNDX' and x['CURRENTVALUE'] and x['CURRENTVALUE']>0]
    if len(valid)!=1:raise ValueError('Missing IMOEX current value')
    row=valid[0]
    baselines={}
    for role,stamp,field in [('periodic','2026-10-26 13:51:00','close'),('daily','2026-10-29 10:06:00','open'),('buy_hold','2026-10-26 13:54:00','close')]:
        if row['SYSTIME'] >= (datetime.fromisoformat(stamp)+timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S'):
            try:baselines[role]=minute(stamp,field)
            except Exception:baselines[role]=None
    return dict(history=history_rows,current=float(row['CURRENTVALUE']),current_date=row['TRADEDATE'],asof=row['SYSTIME'],baselines=baselines)

def cached(start):
    with _lock:
        if _cache['data'] is not None and _cache['start']<=start and monotonic()-_cache['at']<300:return _cache['data'],None
        try:
            result=fetch(start);_cache.update(at=monotonic(),start=start,data=result);return result,None
        except Exception:
            if _cache['data'] is not None and _cache['start']<=start:return _cache['data'],'Последний сохранённый показатель; связь с биржей недоступна.'
            return None,'Данные индекса временно недоступны.'

def reset_comparison(data,portfolio,reset):
    """A reset benchmark waits for the first executed order, never uses October."""
    stamp=reset.get('first_trade_at')
    common=dict(current=data['current'],current_date=data['current_date'],asof=data['asof'],
                strategy_return=portfolio.get('total_return'))
    if not stamp:
        return dict(common,base_date=reset['reset_at'][:10],base_value=None,
                    base_label='новый отсчёт; ожидается первая сделка',pending=True,
                    index_return=0.,index_equity=portfolio.get('initial_capital',100000),
                    difference=portfolio.get('total_return')),None
    local=datetime.fromisoformat(stamp.replace('Z','+00:00')).astimezone(ZoneInfo('Europe/Moscow'))
    minute_stamp=local.replace(second=0,microsecond=0).strftime('%Y-%m-%d %H:%M:%S')
    baseline=_reset_values.get(minute_stamp)
    if baseline is None:
        try:baseline=minute(minute_stamp,'open')
        except Exception:baseline=None
        if baseline and baseline>0:_reset_values[minute_stamp]=baseline
    if not baseline or data['asof']<minute_stamp:
        return None,'Ожидаются данные IMOEX за минуту первой новой сделки: '+minute_stamp+' МСК.'
    index_return=data['current']/baseline-1
    profit=portfolio.get('total_return')
    return dict(common,base_date=minute_stamp[:10],base_value=baseline,
                base_label=minute_stamp+' МСК; открытие минуты первой исполненной заявки (приближение)',
                pending=False,index_return=index_return,
                index_equity=portfolio.get('initial_capital',100000)*(1+index_return),
                difference=None if profit is None else profit-index_return),None


def compare(data,first_dates,portfolios,warning=None,reset_completed=False,resets=None):
    if data is None:return {'available':False,'warning':warning or 'Данные индекса недоступны.'}
    by_role={};unavailable={}
    for p in portfolios:
        role=p['role'];first=first_dates.get(role)
        if not first:continue
        if role in (resets or {}):
            item,error=reset_comparison(data,p,resets[role])
            if item is not None:by_role[role]=item
            else:unavailable[role]=error
            continue
        if role in PERIODIC:
            baseline=data.get('baselines',{}).get('periodic')
            if not baseline:unavailable[role]='Ожидается минутная свеча индекса за 26.10.2026 13:51 МСК.';continue
            base=dict(date='2026-10-26',close=baseline);label='26.10.2026 13:51:45 МСК; приближение — закрытие минутной свечи 13:51:59'
        elif role == 'buy_hold':
            baseline=data.get('baselines',{}).get('buy_hold')
            if not baseline:unavailable[role]='Ожидается минутная свеча индекса за 26.10.2026 13:54 МСК.';continue
            base=dict(date='2026-10-26',close=baseline);label='26.10.2026 13:54:30 МСК; приближение — закрытие минутной свечи 13:54:59'
        elif role.endswith('_daily'):
            baseline=data.get('baselines',{}).get('daily')
            if not reset_completed or not baseline:unavailable[role]='Сравнение начнётся после сброса портфеля и публикации свечи за 29.10.2026 10:06 МСК.';continue
            base=dict(date='2026-10-29',close=baseline);label='29.10.2026 10:06:00 МСК, открытие минутной свечи'
        else:
            previous=[row for row in data['history'] if row['date']<=first]
            if not previous:continue
            base=previous[-1];label='закрытие '+base['date']
        index_return=data['current']/base['close']-1
        if data['current_date']<base['date']:continue
        profit=p.get('total_return');by_role[role]=dict(base_date=base['date'],base_value=base['close'],
            base_label=label,current=data['current'],current_date=data['current_date'],asof=data['asof'],index_return=index_return,
            index_equity=p.get('initial_capital',100000)*(1+index_return),strategy_return=profit,
            difference=None if profit is None else profit-index_return)
    chart=[];base=data.get('baselines',{}).get('periodic')
    if base:
        chart.append(dict(role='imoex',date='2026-10-26',equity=100000.))
        chart.extend(dict(role='imoex',date=r['date'],equity=100000*r['close']/base) for r in data['history'] if '2026-10-26'<=r['date']<data['current_date'])
        if data['current_date']>='2026-10-26':chart.append(dict(role='imoex',date=data['current_date'],equity=100000*data['current']/base))
    chart28=[];base28=next((r['close'] for r in data['history'] if r['date']=='2026-10-28'),None)
    if base28:
        chart28=[dict(role='imoex',date=r['date'],equity=100000*r['close']/base28) for r in data['history'] if '2026-10-28'<=r['date']<data['current_date']]
        if data['current_date']>'2026-10-28':chart28.append(dict(role='imoex',date=data['current_date'],equity=100000*data['current']/base28))
    chart_by_role={}
    for role,item in by_role.items():
        points=[dict(role='imoex',date=item['base_date'],equity=100000.)]
        if not item.get('pending'):
            points.extend(dict(role='imoex',date=r['date'],equity=100000*r['close']/item['base_value'])
                          for r in data['history'] if item['base_date']<=r['date']<data['current_date'])
            if data['current_date']>=item['base_date']:
                points.append(dict(role='imoex',date=data['current_date'],equity=100000*(1+item['index_return'])))
        chart_by_role[role]=points
    # The default graph also follows a reset account, rather than an October baseline.
    if resets:chart=next((chart_by_role[r] for r in resets if r in chart_by_role),[])
    return dict(available=True,by_role=by_role,warning=warning,unavailable_by_role=unavailable,
                chart=chart,chart_by_role=chart_by_role,chart28=chart28)

def for_portfolios(daily,portfolios,anchors=None,reset_completed=False,resets=None):
    first={}
    for r in daily:
        role=r['role'];date=r['date']
        if role not in first or date<first[role]:first[role]=date
    first.update(anchors or {})
    first.update({role:reset['reset_at'][:10] for role,reset in (resets or {}).items()})
    if not first:return {'available':False,'warning':'Сравнение появится после первого дня.'}
    start=(datetime.fromisoformat(min(first.values()))-timedelta(days=14)).date().isoformat()
    data,warning=cached(start);return compare(data,first,portfolios,warning,reset_completed,resets)
