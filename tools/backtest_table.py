"""usage: python tools/backtest_table.py results/top6_deployed_validation_test.csv
Validation (2023-2025: mean annual return, mean Sharpe, worst drawdown) and test (2026 to 20.10) per deployed agent:
every row is the deployed fold-2026 model (or benchmark) replayed on the validation years and the test year with the
tariff «Трейдер» (results/12stock_* by stock12.tools.reevaluate_trader, results/top6_* by conc31_fold2026_valtest)."""
import csv, json, sys
R=str(__import__("pathlib").Path(__file__).resolve().parents[1])+"/"
def agg(rows):
    v=[r for r in rows if r['year'] in ('2023','2024','2025')];t=[r for r in rows if r['year']=='2026'];assert len(v)==3 and len(t)==1,rows
    f=lambda r,k:float(r[k])
    return dict(val=[round(sum(f(r,'total_return') for r in v)/3,4),round(sum(f(r,'excess_sharpe') for r in v)/3,3),round(max(f(r,'max_drawdown') for r in v),4)],
                test=[round(f(t[0],'total_return'),4),round(f(t[0],'excess_sharpe'),3),round(f(t[0],'max_drawdown'),4)])
out=[]
daily=list(csv.DictReader(open(R+'results/12stock_daily_annual.csv')))
for a in ('sac','ppo','td3'):
    out.append(dict(role=a+'_daily',**agg([r for r in daily if r['algorithm']==a and r['variant']=='ensemble' and r['scenario']=='base'])))
per=list(csv.DictReader(open(R+'results/12stock_periodic21_annual.csv')))
for a,role in (('ppo','ppo_reference'),('sac','sac_primary'),('td3','td3_reference')):
    out.append(dict(role=role,**agg([r for r in per if r['algorithm']==a and r['strategy']=='periodic21' and r['scenario']=='base'])))
out.append(dict(role='equal12',**agg([r for r in per if r['strategy']=='buy_hold' and r['scenario']=='base'])))
conc=list(csv.DictReader(open(sys.argv[1])))
for a in ('sac','ppo','td3'):
    out.append(dict(role='conc_'+a,**agg([r for r in conc if r['policy']==a])))
out.append(dict(role='equal31',**agg([r for r in conc if r['policy']=='equal31'])))
print(json.dumps(out,ensure_ascii=False,separators=(',',':')))
