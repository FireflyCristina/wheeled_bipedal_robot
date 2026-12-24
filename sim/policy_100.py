"""Single 200 Hz feed-forward policy. History belongs to the rollout, not the model."""
from collections import deque
import torch
from torch import nn
from full_leg_policy import mirror

LAGS=(0,1,2,4,10,20)
CHANNELS=28


class History:
    def __init__(self,lags=LAGS):
        self.lags=tuple(lags)
        if not self.lags or self.lags[0]!=0 or tuple(sorted(set(self.lags)))!=self.lags or any(
                not isinstance(k,int) for k in self.lags):
            raise ValueError('expected increasing integer lags from zero')
        self.frames=deque(maxlen=self.lags[-1]+1)

    def push(self,frame,reset=None):
        if frame.ndim!=2 or frame.shape[1]!=CHANNELS:
            raise ValueError('expected current normalized [batch,28] sensor frame')
        if reset is not None:
            if reset.dtype!=torch.bool or reset.shape!=(len(frame),):
                raise ValueError('expected per-robot reset mask')
            self.frames=deque((torch.where(reset[:,None],frame,x) for x in self.frames),
                              maxlen=self.frames.maxlen)
        self.frames.appendleft(frame.clone())
        return torch.stack([self.frames[min(i,len(self.frames)-1)] for i in self.lags],1)

    def detach(self):
        self.frames=deque((x.detach() for x in self.frames),maxlen=self.frames.maxlen)


class Policy(nn.Module):
    def __init__(self,lags=LAGS,width=128):
        super().__init__()
        self.lags=History(lags).lags
        self.actor=nn.Sequential(nn.Linear(CHANNELS*len(lags),width),nn.Tanh(),
                                 nn.Linear(width,width),nn.Tanh(),nn.Linear(width,6))
        self.register_buffer('sign',torch.tensor([1.,-1.,1.,-1.,1.,-1.]))

    def forward(self,frames):
        if frames.ndim!=3 or frames.shape[1:]!=(len(self.lags),CHANNELS):
            raise ValueError('expected selected history [batch,frames,28]')
        # One set of weights. Evaluate the reflected observations in the same batch.
        both=torch.cat((frames,mirror(frames)),0).flatten(1)
        a,b=self.actor(both).chunk(2)
        return ((a+b*self.sign)*.5).tanh()
