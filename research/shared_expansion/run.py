"""Three chronological TRAIN folds; bounded training, all six agents, no2026."""
import numpy as np
from research.production_expansion.data import load


def panel_until(dataset,last,late=False):
    """No held-out/future rows or events in the training environment object."""
    p=load(dataset,late_cash=late)
    cutoff=np.datetime64(last)
    for panel in [p,p.teacher_base]:
        length=len(panel.dates)
        stop=int(np.searchsorted(panel.dates,cutoff,side='right'))
        for key,value in list(vars(panel).items()):
            if isinstance(value,np.ndarray) and value.ndim>0 and value.shape[0]==length:
                setattr(panel,key,value[:stop].copy())
        panel.dividends={i:rows for i,rows in panel.dividends.items() if i<stop}
        if hasattr(panel,'split_events'):
            panel.split_events=[event for event in panel.split_events if event[1]<=cutoff]
    return p
