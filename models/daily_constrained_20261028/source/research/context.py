from dataclasses import dataclass
import numpy as np

@dataclass
class Scale:
    mean: np.ndarray
    std: np.ndarray
    market_mean: np.ndarray
    market_std: np.ndarray
    end: int

    @classmethod
    def fit(cls,p,start,end):
        means=[];std=[]
        for j in range(len(p.tickers)):
            x=p.features[start:end+1,j,:4][p.tradable[start:end+1,j]]
            if len(x)<20:raise ValueError('Too few past quotes for normalization')
            means.append(x.mean(0));std.append(np.maximum(x.std(0),.02))
        m=p.market_features[start:end+1]
        return cls(np.array(means),np.array(std),m.mean(0),np.maximum(m.std(0),.01),end)

    def as_dict(self):
        return dict(mean=self.mean.tolist(),std=self.std.tolist(),market_mean=self.market_mean.tolist(),
                    market_std=self.market_std.tolist(),end=self.end)

def fold(p,forecast):
    """Three complete validation years are strictly after the training endpoint."""
    validation=list(range(forecast-3,forecast))
    end=p.period(validation[0])[0]
    ids=np.flatnonzero((p.dates>=np.datetime64('2015-01-01'))&(p.eligible[:,:12].sum(1)>=3))
    start=int(ids[0])
    if start+252>end:raise ValueError('Insufficient non-overlapping training history')
    # The final schema column is a forbidden fund. It need not have existed
    # during training and must not force normalization to read future quotes.
    means=np.zeros((len(p.tickers),4));deviations=np.ones_like(means)
    for j in range(len(p.tickers)-1):
        x=p.features[start:end+1,j,:4][p.tradable[start:end+1,j]]
        if len(x)<20:raise ValueError(f'Insufficient past stock quotes: {p.tickers[j]}')
        means[j]=x.mean(0);deviations[j]=np.maximum(x.std(0),.02)
    market=p.market_features[start:end+1]
    scale=Scale(means,deviations,market.mean(0),np.maximum(market.std(0),.01),end)
    fx=p.fx_raw[start:end+1];mean=fx.mean(0);std=np.maximum(fx.std(0),.01)
    p.fx_features=np.clip((p.fx_raw-mean)/std,-5,5)
    fx_definition=dict(start=start,end=end,mean=mean.tolist(),std=std.tolist())
    p.fx_normalization=fx_definition
    regimes=np.quantile(p.market_ret[20:end+1],[.3,.7]).tolist()
    if any(p.period(year)[0]<end for year in validation):raise ValueError('Training overlaps validation')
    return dict(start=start,end=end,scale=scale,fx=p.fx_features.copy(),regimes=regimes,
                normalization=dict(stock=scale.as_dict(),fx=fx_definition),validation=validation)
