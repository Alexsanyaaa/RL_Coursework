from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


class Panel(SimpleNamespace):
    def period(self,year):
        dates=pd.DatetimeIndex(self.dates);idx=np.flatnonzero(dates.year==year)
        if not len(idx) or idx[0]==0:raise ValueError(f'No complete year {year}')
        return int(idx[0]-1),int(idx[-1])
