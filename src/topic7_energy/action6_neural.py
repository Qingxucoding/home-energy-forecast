"""Frozen single-layer LSTM and stable tensor digest."""
import hashlib
import torch
from torch import nn

class SmallLSTM(nn.Module):
    def __init__(self,hidden):
        super().__init__();self.lstm=nn.LSTM(input_size=1,hidden_size=hidden,num_layers=1,batch_first=True,bias=True,dropout=0);self.head=nn.Linear(hidden,24,bias=True)
    def forward(self,x):
        if x.ndim!=3 or tuple(x.shape[1:])!=(168,1):raise ValueError('Expected B by 168 by 1 inputs')
        z,_=self.lstm(x);return self.head(z[:,-1,:])

def state_digest(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        a=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(tuple(a.shape)).encode());h.update(str(a.dtype).encode());h.update(a.numpy().tobytes())
    return h.hexdigest()
