"""069-style S0 optimization on the full 102/103 plant."""
import argparse
import copy
import json
import math
from pathlib import Path
import time
import torch
from torch.utils.checkpoint import checkpoint
from env_103 import World, State, Policy
from tire_102 import Memory
from pitch_104 import REWARD, mechanical_trim, schedule, band, pitch_cost
from train_104 import measure, save

ROOT=Path(__file__).parent/'runs'/'104_diff'/'s0_069_512'
TRIM=-.042
DRIVE=('servo','target','x','h','torque','volts')


def samples(seed,b,device,world_factory=World):
    torch.manual_seed(seed)
    def rand(scale):
        return (torch.rand(b,device=device)*2-1)*scale
    pitch,rate,speed,yaw=rand(.08),rand(.55),rand(.22),rand(.6)
    u,w=rand(.35),rand(1.2)
    w[:b//3]=0
    u[b//4:b//2]=0
    lean=rand(.21)
    room=.0825*lean.sin().abs()
    height=(.105+rand(.03)).clamp(.085+room,.135-room)
    bias=rand(.025)
    force,moment=rand(.25),rand(.2)
    parked=(u==0)&(w==0)
    offset=rand(.05)*parked
    gain=(1+rand(.18))[:,None].expand(-1,2)
    e=world_factory(TRIM+pitch,speed=speed,rate=rate,gain=gain,bias=bias)
    e.s.velocity[:,5]=yaw
    e.s.velocity[:,10:]=(speed[:,None]-e.m.arm*yaw[:,None]*e.m.direction)/(e.t.radius-e.t.sag)
    e.sensors.v=e.sensors.local_speed(e.s)
    e.sensors.wheel=e.s.velocity[:,10:].clone()
    # Translate the reduced model's initial common/differential motor states to Nm.
    e.drive.torque=e.drive.gain*(force[:,None]+moment[:,None]*e.m.direction)
    e.odo=offset.clone()
    return e,torch.stack((u,w,height,lean),1),offset,parked


def advance(e,action):
    """Recompute the deterministic 5 ms physics interval on backward.
    All changing state needed by the interval is an explicit checkpoint input.
    Sensor sampling and the policy stay outside the checkpoint.
    """
    # Never capture mutable sensor/history buffers in a backward callback:
    # later observations would point back into the checkpoint's own graph.
    base=copy.copy(e)
    base.hist=base.sensors=None
    base.s=base.mem=base.delayed=base.old=None
    base.drive=copy.copy(e.drive)
    for k in (*DRIVE,'pending'):
        setattr(base.drive,k,None)
    def interval(a,*state):
        x=copy.copy(base)
        x.drive=copy.copy(base.drive)
        x.s=State(*state[:5])
        x.mem=Memory(*state[5:7])
        for k,t in zip(DRIVE,state[7:]):
            setattr(x.drive,k,t)
        x.advance(a)
        return (*x.s,*x.mem,*x.delayed,*(getattr(x.drive,k) for k in DRIVE),x.fall,x.air)
    out=checkpoint(interval,action,*e.s,*e.mem,*(getattr(e.drive,k) for k in DRIVE),
                   use_reentrant=True,preserve_rng_state=False)
    e.s=State(*out[:5])
    e.mem=Memory(*out[5:7])
    e.delayed=State(*out[7:12])
    for k,t in zip(DRIVE,out[12:18]):
        setattr(e.drive,k,t)
    e.fall,e.air=out[18:]
    e.drive.tick+=5
    e.old=action


def terms(e,cmd,action,displacement,parked,until=None):
    v,w,_,_,p,dp,_=measure(e).unbind(1)
    u,y,height,lean=cmd.unbind(1)
    if until is None:
        until=schedule(v.detach(),w.detach(),cmd)
    free,rate=band(parked,until,max(0,e.drive.tick-5)*.001)
    trim=mechanical_trim(e.m,e.s,e.scale,e.battery)
    mid=.11+.025*action[:,2]
    off=.0825*torch.sin(math.radians(12)*action[:,3])
    room=.0825*lean.sin().abs()
    return torch.stack((
        pitch_cost(p,trim,dp,free,rate),
        ((v-u)/.23).square(),((w-y)/.65).square(),
        .45*((mid-height)/.018).square(),.45*((off-.0825*lean.sin())/.014).square(),
        .5*((room+(mid-.11).abs()-.025).relu()/.01).square(),
        parked*(displacement/.08).square()),1)


def rollout(net,seed,b,ticks,device,training,stop=None,recompute=True,prepare=None,
            *,world_factory=World,advance_fn=advance):
    e,cmd,offset,parked=samples(seed,b,device,world_factory)
    if prepare is not None:
        prepare(e,seed)
    initial=e.s
    until=schedule(initial.velocity[:,0],initial.velocity[:,5],cmd)
    total=0
    travel=0
    held=None
    for i in range(ticks):
        if i%10==0 and stop is not None and stop.exists():
            raise InterruptedError('STOP')
        active=~e.fall
        obs=e.observe(cmd)
        action=net(obs)
        if i%4==0:
            held=action[:,2:4]
        # 069 cold training does not train horizontal leg travel.
        action=torch.cat((action[:,:2],held,torch.zeros_like(action[:,4:])),1)
        if training and recompute:
            advance_fn(e,action)
        else:
            e.advance(action)
        displacement=offset+(e.s.xyz[:,0]-initial.xyz[:,0])
        values=terms(e,cmd,action,displacement,parked,until)
        total=total+torch.where(active[:,None],values,0.)+torch.nn.functional.pad(
            20*e.fall.float()[:,None],(0,6))
        travel=travel+displacement.detach().abs()*parked
        if e.fall.any():
            e.s=State(*(torch.where(e.fall.view(-1,*([1]*(x.ndim-1))),x0,x)
                        for x0,x in zip(initial,e.s)))
            e.mem=e.mem.reset(e.fall)
    avg=total.mean(0)/ticks
    loss=avg.sum()
    if training:
        loss.backward()
    return dict(loss=loss.detach().item(),falls=int(e.fall.sum()),parked=int(parked.sum()),
                park_mm=float(travel.sum()*1000/(ticks*parked.sum().clamp_min(1))),
                terms=avg.detach().tolist())


def policy():
    net=Policy()
    with torch.no_grad():
        net.actor[-1].weight[4:].zero_()
        net.actor[-1].bias[4:].zero_()
    return net


def train(root=ROOT,steps=100,seed=104069,batch=512,ticks=100,device='cuda',
          resume=False,interval=10,workers=4):
    if min(steps,batch,ticks,interval,workers)<1:
        raise ValueError('positive settings required')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net=policy().to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.0015)
    config=dict(version='104_s0_069_transfer',batch=batch,ticks=ticks,seed=seed,interval=interval,
                lr=.0015,clip=1.,device=device,reward=REWARD)
    start=0
    best=None
    streak=0
    if resume:
        ck=torch.load(root/'latest.pt',map_location='cpu',weights_only=True)
        # Upgrade an unversioned 069-style loss once. The MuJoCo selector
        # is unchanged, so its best and zero-fall streak are comparable.
        previous=ck['config'].copy()
        previous.setdefault('reward',REWARD)
        if previous!=config:
            raise ValueError('incompatible resume')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start=ck['step']+1
        best,streak=ck['best'],ck['streak']
    else:
        root.mkdir(parents=True,exist_ok=False)
        (root/'recipe.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    stop=root/'STOP'
    if stop.exists():
        print('STOP is present. Training remains paused.',flush=True)
        return
    (root/'reward_pitch_bands_v1.json').write_text(json.dumps(REWARD,indent=2),encoding='utf8')
    print(root,config,flush=True)
    if start==0:
        save(root/'latest.pt',dict(config=config,step=-1,best=None,streak=0,
                                  model=net.state_dict(),opt=opt.state_dict()))
    for step in range(start,steps+1):
        began=time.monotonic()
        row=dict(step=step,reward=REWARD['name'])
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(device)
        print('S0',step,'/',steps,flush=True)
        try:
            if step:
                if step in (201,401):
                    opt.param_groups[0]['lr']*=.45
                opt.zero_grad(set_to_none=True)
                row.update(rollout(net,seed+step,batch,ticks,device,True,stop))
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                row['grad']=float(norm)
            if step%interval==0 or step==steps:
                with torch.no_grad():
                    val=rollout(net,901037,batch,ticks,device,False,stop)
                if not math.isfinite(val['loss']):
                    raise FloatingPointError('invalid validation loss')
                from validate_cold_104 import validate
                print('short validation',val['loss'],'falls',val['falls'],'starting 069 suite',flush=True)
                check=validate(net,stop,workers,streak)
                score=check['validation_return']
                streak=streak+1 if step and not check['falls'] else 0
                improved=best is None or score>best
                if improved:
                    best=score
                row.update(short=val,validation_return=score,val_falls=check['falls'],
                           streak=streak,transfer_passed=check.get('transfer_passed'))
                (root/f'validation{step:03}.json').write_text(json.dumps(check,indent=2,allow_nan=False),
                                                             encoding='utf8')
        except (InterruptedError,KeyboardInterrupt):
            print('Stopped before commit. Resume from latest.pt.',flush=True)
            return
        data=dict(config=config,step=step,best=best,streak=streak,model=net.state_dict(),opt=opt.state_dict())
        if 'validation_return' in row:
            save(root/f'step{step:03}.pt',data)
            if improved:
                save(root/'best.pt',data)
            if check.get('transfer_passed') and not (root/'cold.pt').exists():
                save(root/'cold.pt',data)
        save(root/'latest.pt',data)
        row.update(seconds=round(time.monotonic()-began,2),best=best)
        if device.startswith('cuda'):
            row.update(peak_allocated_MiB=round(torch.cuda.max_memory_allocated(device)/2**20),
                       live_allocated_MiB=round(torch.cuda.memory_allocated(device)/2**20,2))
        with (root/'training.jsonl').open('a') as log:
            print(json.dumps(row,allow_nan=False),file=log)
        print(row,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--seed',type=int,default=104069)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--ticks',type=int,default=100)
    p.add_argument('--interval',type=int,default=10)
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    train(**vars(p.parse_args()))


if __name__=='__main__':
    main()
