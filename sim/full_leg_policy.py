"""Six outputs with exact reflection equivariance, including during cold start."""
import torch
from torch import nn

ODD = [2,3,4,8,11,13,15,17,19,21]


def mirror(x):
    y = x.clone()
    y[..., ODD] *= -1
    if x.shape[-1] in (25,28,32):
        y[...,22:24] *= -1  # heading and cross-track errors; parking is invariant
    if x.shape[-1] in (28,32):
        y[...,26] *= -1  # yaw reference, phase is invariant
    if x.shape[-1] == 32:
        y[...,28] *= -1  # signed yaw displacement from the stationary anchor
    y[..., [5,6]] = x[..., [6,5]]
    return y


class ActorCritic(nn.Module):
    channels = 22

    def __init__(self, width=128, history=8, hz=200):
        super().__init__()
        assert history == 8 and hz == 200
        def network(n):
            return nn.Sequential(nn.Linear(history*self.channels,width), nn.Tanh(), nn.Linear(width,width),
                                 nn.Tanh(), nn.Linear(width,n))
        self.actor = network(6)
        self.critic = network(1)
        self.register_buffer("sign",torch.tensor([1.,-1.,1.,-1.,1.,-1.]))
        with torch.no_grad():
            self.actor[-1].weight[4:].zero_()
            self.actor[-1].bias[4:].zero_()
            self.actor[0].weight.view(width,8,self.channels)[:,:,18:].zero_()

    def forward(self,x):
        cold = x.shape[-1] == 144
        if cold:
            x = nn.functional.pad(x.reshape(-1,8,18),(0,self.channels-18)).flatten(1)
        other = mirror(x.reshape(-1,8,self.channels)).flatten(1)
        y = (.5*(self.actor(x)+self.actor(other)*self.sign)).tanh()
        return y[:,:4] if cold else y


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import cold_balance
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--seed',type=int,default=57001)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    from full_leg_checkpoint import save
    if args.steps<1:
        p.error('steps must be positive')
    if not args.resume:
        args.root.mkdir(parents=True,exist_ok=False)
    try:
        net = cold_balance.train(args.root,args.seed,args.steps,ActorCritic,boost=False,resume=args.resume)
    except KeyboardInterrupt:
        print('S0 paused. Clear STOP if present and rerun with --resume.',flush=True)
        raise SystemExit(130)
    save(args.root/'cold.pt',dict(model=net.state_dict(),stage=0,seed=args.seed,steps=args.steps))
