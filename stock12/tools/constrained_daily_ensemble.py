"""Equal-weight action ensemble of the four trained daily controllers: every model acts on the same portfolio state."""
import numpy as np


class MeanAction:
    def __init__(self,models):self.models=models
    def predict(self,obs,deterministic=True):
        return np.stack([m.predict(obs,deterministic=True)[0] for m in self.models]).mean(0).astype(np.float32),None

