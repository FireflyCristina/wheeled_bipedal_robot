"""104 training entry. The short-rollout helpers are retained for regression tests."""
from pathlib import Path
import torch
from env_103 import World, Policy, angles
from scene_103 import Ground, pulses, external

ROOT=Path(__file__).parent/'runs'/'104_diff'/'contact100'


@torch.no_grad()
def initial():
    # Seed simple feedback directly in the MLP. All coefficients remain trainable.
    net=Policy()
    a,b,c=net.actor[::2]
    a.bias.zero_()
    b.bias.zero_()
    c.bias.zero_()
    c.weight.zero_()
    a.weight[:6].zero_()
    b.weight[:6].zero_()
    for j in range(6):
        b.weight[j,j]=1
        c.weight[j,j]=3.
    a.weight[0,[0,1,5,6,10,9]]=torch.tensor([1.5,1.8,.48,.48,-.63,.08])/3
    a.bias[0]=.42/3
    a.weight[1,[4,11]]=torch.tensor([.42,-.45])/3
    a.weight[2,12]=.33
    a.weight[3,13]=.32
    c.bias[2]=-.42
    return net


def tasks(seed,b,n,difficulty):
    torch.manual_seed(seed)
    def rand(*dims):
        return torch.rand(b,*dims)*2-1
    k=difficulty
    speed=rand()*.30
    speed[0]=0
    sign=torch.where(speed>=0,1.,-1.)
    size=.010+.005*rand()
    direction=rand().sign()
    terrain=torch.stack((k*.001*rand(),46+20*rand(),9*rand(),3*rand(),
                         sign*(size+.022+.007*rand()),direction*.07,size,
                         .083+.045*rand(),(.0016+.0012*rand())*k),1)
    terrain[::3,0]=0
    terrain[::2,8]=0
    e=World(-.042+.045*rand(),speed,.4*rand(),1+.035*rand(13),1+.055*rand(2),
            Ground(terrain),.002*rand())
    cmd=torch.stack((rand()*.5,rand()*1.6,.103+.012*rand(),rand()*.075),1)
    cmd[::3,:2]=0
    cmd[1::3,1]=0
    cmd[::2,2:]=torch.tensor([.10,0.])
    commands=cmd[None].repeat(n,1,1)
    commands[:n//4,1::2,0]=speed[1::2]
    force=rand(2,3)*torch.tensor([1.2,.8,.25])*k
    force[::3]=0
    force[1::3,1]=0
    push=pulses(n,torch.randint(0,n-2,(b,2)),torch.randint(2,7,(b,2)),force,rand(2,3)*.04)
    return e,commands,push


def measure(e):
    s=e.s
    p,r,y=angles(s).unbind(1)
    v=(s.velocity[:,:2]*torch.stack((y.cos(),y.sin()),1)).sum(1)
    pos=e.m.links(s.hip)[0][:,-2:]
    h=-pos[:,:,2].mean(1)
    return torch.stack((v,s.velocity[:,5],h,r,p,s.velocity[:,4],s.velocity[:,3]),1)


def rollout(net,seed,b,n,k):
    e,commands,push=tasks(seed,b,n,k)
    total=0
    for i,cmd in enumerate(commands):
        action=net(e.observe(cmd))
        e.advance(action,external(e.s,push[i]))
        v,w,h,r,p,dp,dr=measure(e).unbind(1)
        u,y,z,l=cmd.unbind(1)
        risk=((p.abs()-.23).relu()/.075).square()+((r.abs()-.20).relu()/.08).square()
        cost=((v-u)/.45).square()+.32*((w-y)/1.6).square()+.12*((h-z)/.02).square()
        cost=cost+.14*((r-l)/.12).square()+.08*dr.square()+.10*dp.square()
        cost=cost+.18*((p+.042)/.15).square()+risk+20*e.fall.float()
        total=total+cost*(1+i/n)
    return total.mean()/n,e.fall.sum().item()


def save(path,data):
    temp=path.with_suffix('.tmp')
    torch.save(data,temp)
    temp.replace(path)


def train(*args,**kwargs):
    from cold_104 import train as cold
    return cold(*args,**kwargs)


if __name__=='__main__':
    from cold_104 import main
    main()
