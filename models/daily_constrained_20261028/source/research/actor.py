import numpy as np

class Actor:
    def __init__(self,path,layers,inputs,outputs):
        with np.load(path,allow_pickle=False) as data:self.arrays={k:data[k] for k in data.files}
        self.layers,self.inputs,self.outputs=layers,inputs,outputs
    def predict(self,obs):
        x=np.asarray(obs,dtype=np.float32)
        if x.shape[-1]!=self.inputs or not np.isfinite(x).all():raise ValueError('Invalid inference observation')
        for layer in self.layers:
            kind=layer['op']
            if kind=='linear':x=x@self.arrays[layer['weight']].T+self.arrays[layer['bias']]
            elif kind=='tanh':x=np.tanh(x)
            elif kind=='relu':x=np.maximum(x,0)
            elif kind=='clip':x=np.clip(x,-1,1)
            else:raise ValueError('Unknown actor operation')
        if x.shape[-1]!=self.outputs or not np.isfinite(x).all():raise ValueError('Invalid inference output')
        return x
