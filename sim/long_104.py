"""104 S0 curriculum with optional continuous long episodes."""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from env_103 import World, angles, State
from scene_103 import Ground, external, pulses
from train_104 import initial, measure, save

ROOT=Path(__file__).parent/'runs'/'104_diff'/'staged'


def horizon(step):
    # Match cold_balance at 200 Hz, counting optimizer steps from one.
    return 36 if step<=40 else 64 if step<=140 else 96


def sequences(seed,b,n,difficulty):
    if n<1:
        raise ValueError('positive sequence length required')
    torch.manual_seed(seed)
    def rnd(*dims):
        return torch.rand(b,*dims)*2-1
    groups=torch.arange(b)%6
    sign=rnd().sign()
    size=.024+.012*rnd()
    rough=(groups>=3).float()
    amp=.0014*difficulty*rough*rnd()
    height=(groups>=4)*(.002+.001*rnd())*difficulty
    if n<=200:
        # One target per short episode. Randomize ongoing motion independently
        # so a zero target includes braking and a nonzero target includes reversals.
        speed=.22*rnd()
        speed[groups==0]=0.
        speed[groups>=4]=sign[groups>=4]*(.16+.06*rnd()[groups>=4])
        edge=.021+.009*(rnd()+1)
        road=torch.stack((amp,40+16*rnd(),10*rnd(),rnd()*3,sign*(edge+size),
                          rnd().sign()*.07,size,.088+.043*rnd(),height),1)
        e=World(-.042+.08*rnd(),speed,.55*rnd(),1+.035*rnd(13),1+.055*rnd(2),
                Ground(road),.002*rnd())
        e.s.velocity[:,5]=.6*rnd()
        e.sensors.v=e.sensors.local_speed(e.s)
        u=.5*rnd()
        w=1.6*rnd()
        u[(groups==0)|(groups==2)|(groups==3)]=0
        w[(groups==0)|(groups==1)|(groups==3)]=0
        lean=.14*rnd()
        h=.11+.025*rnd()
        room=.0825*lean.sin().abs()
        h=h.clamp(.085+room,.135-room)
        h[groups==0]=.1
        lean[groups==0]=0.
        cmd=torch.stack((u,w,h,lean),1)[None].expand(n,-1,-1)
        force=rnd(2,3)*torch.tensor([1.3,.7,.25])*difficulty
        force[groups<3]=0
        force[groups<5,1]=0
        start=torch.randint(0,max(1,n-4),(b,2))
        duration=torch.randint(5,17,(b,2)).minimum(n-start)
        return e,cmd,pulses(n,start,duration,force,rnd(2,3)*.04)
    road=torch.stack((amp,40+16*rnd(),10*rnd(),rnd()*3,sign*(.18+.07*rnd()),
                      rnd().sign()*.07,size,.088+.043*rnd(),height),1)
    e=World(-.042+.018*rnd(),.02*rnd(),.12*rnd(),1+.035*rnd(13),1+.055*rnd(2),
            Ground(road),.002*rnd())
    cmd=torch.zeros(n,b,4)
    cmd[:,:,2]=.1
    # Vary the transition times independently. Initial hold, drive, turn, brake,
    # reverse, second turn and final hold. One lane isolates stationary balance.
    times=(torch.tensor([.07,.23,.36,.52,.69,.81])[None]+.026*rnd(6))*n
    phase=(torch.arange(n)[:,None,None]>=times).sum(-1)
    first=(phase==1)|(phase==2)
    second=(phase==4)|(phase==5)
    moving=(first|second)&(groups!=0)&(groups!=2)
    turning=((phase==2)|(phase==5)|(groups==2))&(first|second)&(groups!=1)
    cmd[:,:,0]=moving*sign*(first*(.35+.15*rnd())-second*(.31+.13*rnd()))
    cmd[:,:,1]=turning*rnd().sign()*(first*(1.1+.5*rnd())-second*(1.1+.5*rnd()))
    cmd[:,:,2]+=(groups>=3)*(first*(.012+.006*rnd())-second*(.006+.003*rnd()))
    cmd[:,:,3]=(groups>=3)*(first.float()-second.float())*.085*rnd()
    count=torch.randint(0,4,(b,))
    count[0]=2
    force=rnd(3,3)*torch.tensor([1.3,.7,.25])*difficulty
    force=force*(torch.arange(3)<count[:,None])[...,None]
    start=torch.randint(40,n-80,(b,3))
    duration=torch.randint(5,17,(b,3))
    return e,cmd,pulses(n,start,duration,force,rnd(3,3)*.04)


def truncate(e):
    # Cut gradient edges only. No numerical state or control clock is reset.
    for field in ('s','delayed'):
        setattr(e,field,State(*(a.detach() for a in getattr(e,field))))
    e.mem=e.mem.detach()
    e.drive.detach()
    e.hist.detach()
    for obj in (e,e.sensors):
        for name,value in vars(obj).items():
            if torch.is_tensor(value):
                setattr(obj,name,value.detach())


def cost(e,cmd):
    v,w,h,r,p,dp,dr=measure(e).unbind(1)
    u,y,z,l=cmd.unbind(1)
    risk=((p.abs()-.23).relu()/.075).square()+((r.abs()-.20).relu()/.08).square()
    return (((v-u)/.45).square()+.32*((w-y)/1.6).square()+.12*((h-z)/.02).square()
            +.14*((r-l)/.12).square()+.08*dr.square()+.10*dp.square()
            +.18*((p+.042)/.15).square()+risk)


def episode(net,seed,b,n,window,difficulty,training,stop=None):
    e,commands,push=sequences(seed,b,n,difficulty)
    initial_state=e.s
    total=0.
    for left in range(0,n,window):
        if stop is not None and stop.exists():
            raise InterruptedError('STOP')
        loss=0
        for i in range(left,min(left+window,n)):
            cmd=commands[i]
            active=~e.fall
            action=net(e.observe(cmd))
            s=e.advance(action,external(e.s,push[i]))
            value=torch.where(active,cost(e,cmd),0.)+20*e.fall.float()
            loss=loss+value.mean()/n
            if e.fall.any():
                # Failed lanes retain the terminal penalty through the full duration.
                e.s=State(*(torch.where(e.fall.view(-1,*([1]*(x.ndim-1))),x0,x)
                            for x0,x in zip(initial_state,s)))
                e.mem=e.mem.reset(e.fall)
        total+=loss.detach().item()
        if training:
            loss.backward()
        truncate(e)
        del loss
        if (left//window+1)%5==0 or left+window>=n:
            print('train' if training else 'eval',e.drive.tick,'ms /',5*n,
                  'falls',int(e.fall.sum()),'loss',round(total,5),flush=True)
    if e.drive.tick!=n*5 or not math.isfinite(total):
        raise RuntimeError('invalid rollout')
    return total,int(e.fall.sum())


def train(root,steps,seed,batch,ticks,window,resume,init,interval):
    if min(steps,batch,window,interval)<1 or (ticks is not None and ticks<1):
        raise ValueError('positive settings required')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net=initial()
    opt=torch.optim.Adam(net.parameters(),lr=.00012)
    validation_ticks=ticks if ticks is not None else 96
    config=dict(version='staged104',validation_ticks=validation_ticks,seed=seed,batch=batch,ticks=ticks,window=window,interval=interval)
    start=0
    best=float('inf')
    if resume:
        ck=torch.load(root/'latest.pt',map_location='cpu',weights_only=True)
        if init or ck['config']!=config:
            raise ValueError('incompatible resume')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start=ck['step']+1
        best=ck['best']
    else:
        if init:
            net.load_state_dict(torch.load(init,map_location='cpu',weights_only=True)['model'])
        root.mkdir(parents=True,exist_ok=False)
        (root/'source.txt').write_text(str(init or 'feedback initialization'),encoding='utf8')
    stop=root/'STOP'
    for step in range(start,steps+1):
        began=time.monotonic()
        n=ticks if ticks is not None else horizon(step)
        row=dict(step=step,train_ticks=n if step else 0)
        print('update',step,'/',steps,flush=True)
        try:
            if step:
                opt.zero_grad(set_to_none=True)
                loss,falls=episode(net,seed+step,batch,n,window,min(1.,.4+.01*step),True,stop)
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                row.update(loss=loss,falls=falls,grad=float(grad))
            if step%interval==0 or step==steps:
                with torch.no_grad():
                    score,f=episode(net,901037,6,validation_ticks,window,1.,False,stop)
                row.update(validation=score,val_falls=f,validation_ticks=validation_ticks)
                best=min(best,score)
        except (InterruptedError,KeyboardInterrupt):
            print('Interrupted before commit. Resume from the last completed update.',flush=True)
            return
        data=dict(config=config,step=step,best=best,model=net.state_dict(),opt=opt.state_dict())
        if 'validation' in row:
            save(root/f'step{step:03}.pt',data)
            if best==score:
                save(root/'best.pt',data)
        save(root/'latest.pt',data)
        row.update(seconds=round(time.monotonic()-began,2),best=best)
        with (root/'training.jsonl').open('a') as log:
            print(json.dumps(row,allow_nan=False),file=log)
        print(row,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--seed',type=int,default=104000)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--ticks',type=int,help='override 36/64/96 control ticks with fixed length')
    p.add_argument('--window',type=int,default=96)
    p.add_argument('--interval',type=int,default=10)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--init',type=Path)
    train(**vars(p.parse_args()))


if __name__=='__main__':
    main()
