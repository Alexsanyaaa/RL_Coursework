"""Rebuild historical table for 12 equities and the price index."""
import pandas as pd
from stock12.imoex_benchmark import load_history,year_result
from stock12.panel import load_panel
p=load_panel()
df=pd.read_csv('results/12stock_periodic21_walkforward.csv')
a=df[df.scenario=='base'].copy()
b=pd.DataFrame([year_result(p,y,load_history())[1] for y in range(2023,2027)])
b['algorithm']='IMOEX'
cols=['total_return','excess_sharpe','max_drawdown']
out=pd.concat([a,b])[['algorithm','year']+cols]
out.to_csv('results/comparison.csv',index=False)
print(out.groupby('algorithm')[cols].mean())
print(b.last_source_date)
