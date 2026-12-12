import argparse
from datetime import datetime, timezone, date, timedelta
import json
from pathlib import Path
import sys
import time
import signal
import threading

from common.artifacts import file_lock, atomic_json
from live.api import SandboxAPI, ApiError
from live.engine import Engine, DEFAULT_RUN
from live.feed import MSK


def configure_trial(store,start_date=None,days=None,no_end_date=False):
    old=store.get('trial')
    if old:
        if start_date and start_date!=old['start_date']:
            raise ValueError('Начало уже зафиксировано; для другого периода используйте новый --out')
        if no_end_date:
            value=dict(old,end_date=None,days=None)
            if value!=old:store.set('trial',value)
            return value
        if days is not None and days!=old['days']:
            raise ValueError('Продолжительность уже зафиксирована; используйте новый --out')
        return old
    first=date.fromisoformat(start_date) if start_date else datetime.now(MSK).date()
    count=14 if days is None else days
    value=dict(start_date=first.isoformat(),end_date=None if no_end_date else (first+timedelta(days=count)).isoformat(),days=None if no_end_date else count)
    store.set('trial',value)
    return value


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description='Виртуальная торговля SAC: только песочница T-Invest')
    parser.add_argument('command',choices=('check','init','once','run','status','stop','preview'))
    parser.add_argument('--out',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--interval',type=int,default=60)
    parser.add_argument('--start-date',type=date.fromisoformat,help='Начало наблюдения, дата МСК; до неё заявки не отправляются')
    parser.add_argument('--days',type=int,help='Продолжительность в календарных днях, по умолчанию14')
    parser.add_argument('--no-end-date',action='store_true',help='Без даты окончания; сохраняет исходное начало наблюдения')
    args=parser.parse_args()
    if args.no_end_date and args.days is not None:parser.error('--no-end-date несовместим с --days')
    if not 30<=args.interval<=3600:
        parser.error('Интервал от 30 до 3600 секунд')
    if args.days is not None and not 1<=args.days<=90:parser.error('Продолжительность1..90 дней')
    if args.command=='stop':
        args.out.mkdir(parents=True,exist_ok=True); (args.out/'.stop').touch()
        print('Запрошена остановка после сверки текущего действия; счета и журнал сохранены.'); return 0
    if args.command=='status':
        path=args.out/'status.json'
        print(path.read_text(encoding='utf-8') if path.exists() else 'Прогон ещё не создан.'); return 0
    engine=None; stopped=threading.Event(); old_term=None
    try:
        if args.command=='check':
            api=SandboxAPI(); accounts=api.sandbox('GetSandboxAccounts').get('accounts',[])
            print('Токен действует. Адрес: sandbox-invest-public-api.tbank.ru. Виртуальных счетов:',len(accounts)); return 0
        with file_lock(args.out/'.run.lock'):
            engine=Engine(args.out)
            if args.command=='init':
                engine.initialize(); print('Подготовлены 4 виртуальных счёта по 100 000 ₽. Заявки не отправлялись.'); return 0
            if args.command=='preview':
                if not engine.store.get('config',{}).get('status')=='ready':
                    raise ApiError('Сначала подготовьте виртуальные счета командой init')
                panel,_=engine.data(datetime.now(timezone.utc))
                from live.policies import Policies,ROLES
                from live.ledger import mark_daily
                mark_daily(engine.store,panel,ROLES,str(panel.dates[-1]))
                policies=Policies(panel)
                for role in ROLES:
                    weights,digest=policies.targets(engine.store,panel,role,str(panel.dates[-1]))
                    print(role,'signal',str(panel.dates[-1]),'targets',
                        {t:round(float(w),4) for t,w in zip(panel.tickers,weights)} if weights is not None else 'hold')
                print('Только расчёт; заявки не отправлялись.'); return 0
            if args.command=='run':
                configure_trial(engine.store,args.start_date.isoformat() if args.start_date else None,args.days,args.no_end_date)
            old_term=signal.signal(signal.SIGTERM,lambda *_:stopped.set())
            (args.out/'.stop').unlink(missing_ok=True)
            (args.out/'.active').write_text(str(__import__('os').getpid()))
            while True:
                result={'status':'error'}
                try:
                    result=engine.step()
                    print(result['updated_at'],result['status'],flush=True)
                except Exception as exc:
                    # HTTP errors were sanitized by the client; never dump env/headers.
                    message=str(exc) if isinstance(exc,(ApiError,ValueError,RuntimeError)) else type(exc).__name__
                    engine.publish('error',message)
                    print('[error]',message,flush=True)
                    if args.command=='once':return 1
                if args.command=='once' or (args.out/'.stop').exists() or stopped.is_set() or result.get('status')=='completed':
                    engine.publish('stopped' if (args.out/'.stop').exists() or stopped.is_set() else result['status'])
                    break
                # The stop marker is checked each second; no repeated submission
                # while an ambiguous external action is awaiting reconciliation.
                for _ in range(args.interval):
                    if (args.out/'.stop').exists() or stopped.is_set():break
                    stopped.wait(1)
                if (args.out/'.stop').exists() or stopped.is_set():
                    engine.publish('stopped'); break
        return 0
    except KeyboardInterrupt:
        if engine:engine.publish('stopped')
        print('Остановлено. Следующий запуск сверит незавершённые действия.'); return 130
    except Exception as exc:
        message=str(exc) if isinstance(exc,(ApiError,ValueError,RuntimeError)) else type(exc).__name__
        print('[error]',message); return 1
    finally:
        if old_term is not None:signal.signal(signal.SIGTERM,old_term)
        if engine:(args.out/'.active').unlink(missing_ok=True)
        if engine:engine.close()


if __name__=='__main__':
    raise SystemExit(main())
