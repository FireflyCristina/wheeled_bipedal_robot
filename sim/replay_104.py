"""Deterministic held-out full-physics scenes. Scene batch shares only weights."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from env_103 import Policy, World, angles
from train_104 import measure
from scene_103 import Ground, pulses, external

NAMES=('stand','drive','release','pivot','arc','height','lean','push','rough','block','mixed','mirror')
TITLES=('静置','前进与后退','满杆制动','原地转向','弧线行驶','升降','左右侧倾','外力恢复','起伏路面','单侧障碍','组合指令','镜像组合')


def suite(seconds):
    n=round(seconds*200)
    b=len(NAMES)
    t=torch.arange(n)/200
    cmd=torch.zeros(n,b,4)
    cmd[:,:,2]=.1
    f=((t>=.08*seconds)&(t<.37*seconds)).float()
    g=((t>=.53*seconds)&(t<.81*seconds)).float()
    q=f-g
    cmd[:,1,0]=.32*q
    cmd[:,2,0]=.5*f
    cmd[:,3,1]=1.35*q
    cmd[:,4,0]=.25*(f+g)
    cmd[:,4,1]=1.05*q
    cmd[:,5,2]+=.022*f-.008*g
    cmd[:,6,3]=.105*q
    cmd[:,8,0]=.28*q
    cmd[:,9,0]=.33*(f+g)
    cmd[:,10,0]=.28*q
    cmd[:,10,1]=.9*(f+g)
    cmd[:,10,2]+=.012*f
    cmd[:,10,3]=.05*q
    cmd[:,11]=cmd[:,10]*torch.tensor([1,-1,1,-1])
    ground=torch.zeros(b,9)
    ground[8]=torch.tensor([.0017,36.,12.,0.,0.,0.,0.,0.,0.])
    ground[9]=torch.tensor([0.,0.,0.,0.,.21,.0825,.032,.052,.003])
    ground[10]=torch.tensor([.0007,52.,9.,0.,0.,0.,0.,0.,0.])
    ground[11]=ground[10].clone()
    ground[11,2]*=-1
    start=torch.zeros(b,2,dtype=torch.long)
    duration=start.clone()
    force=torch.zeros(b,2,3)
    arm=force.clone()
    start[7]=torch.tensor([.24,.62])*n
    duration[7]=torch.tensor([14,10])
    force[7]=torch.tensor([[1.25,.18,0.],[-1.4,-.32,0.]])
    arm[7,:,2]=.023
    start[10:]=torch.tensor([.28,.71])*n
    duration[10:]=8
    force[10:,:,0]=torch.tensor([-.8,.8])
    force[10,:,1]=.4
    force[11,:,1]=-.4
    return cmd,ground,pulses(n,start,duration,force,arm)


def key(checkpoint,seconds):
    digest=hashlib.sha256(checkpoint.read_bytes()+str(float(seconds)).encode())
    import inspect
    digest.update(inspect.getsource(measure).encode())
    for name in ('replay_104','mujoco_model','env_103','scene_103','tire_102','drive_101',
                 'dynamics_101','mechanics_100','policy_100','full_leg_policy','robot_parameters'):
        digest.update(Path(__file__).with_name(name+('.json' if name=='robot_parameters' else '.py')).read_bytes())
    return digest.hexdigest()


@torch.no_grad()
def replay(checkpoint,out,seconds,refresh=False):
    torch.set_num_threads(1)
    torch.manual_seed(104901)
    out.mkdir(parents=True,exist_ok=True)
    target=out/'traces.npz'
    digest=key(checkpoint,seconds)
    if not refresh and target.exists():
        with np.load(target) as data:
            if str(data['digest'])==digest:
                return target
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cold=ck.get('config',{}).get('version') in ('104_s0_069_transfer','105_d8')
    policy=Policy(width=ck['model']['actor.0.bias'].numel()).eval()
    policy.load_state_dict(ck['model'])
    cmd,ground,events=suite(seconds)
    b=len(ground)
    e=World(torch.full((b,),-.042),terrain=Ground(ground))
    initial=e.s
    end=torch.full((b,),len(cmd),dtype=torch.long)
    rows=[]
    for i,c in enumerate(cmd):
        action=policy(e.observe(c))
        if cold and i%4:
            action[:,2:]=e.old[:,2:]
        s=e.advance(action,external(e.s,events[i]))
        end=torch.where(e.fall&(end>i),i+1,end)
        motion=measure(e)
        pos=e.m.links(s.hip)[0][:,-2:]
        sample=torch.cat((s.xyz,s.rotation.flatten(1),s.hip,s.axle,motion,
                          pos[:,:,0],e.drive.volts,e.air.float(),angles(s)[:,2:3],action),1)
        if not torch.isfinite(sample).all():
            raise FloatingPointError(i)
        rows.append(sample)
        if e.fall.any():
            # Keep completed lanes from running outside the mechanism's range.
            e.s=type(s)(*(torch.where(e.fall.view(-1,*([1]*(v.ndim-1))),v0,v)
                         for v0,v in zip(initial,s)))
            e.mem=e.mem.reset(e.fall)
        if i%200==199:
            print('step',ck['step'],'seconds',(i+1)/200,'falls',int(e.fall.sum()),flush=True)
        if e.fall.all():
            break
    x=torch.stack(rows).numpy()
    report=[]
    for j,name in enumerate(NAMES):
        n=int(end[j])
        a=x[:n,j]
        error=np.abs(a[:,18:22]-cmd[:n,j].numpy())
        report.append(dict(case=name,seconds=n/200,fall=bool(e.fall[j]),mae=error.mean(0).tolist(),
                           max_pitch_deg=float(np.rad2deg(abs(a[:,22]).max())),peak_v=float(abs(a[:,18]).max()),
                           peak_yaw=float(abs(a[:,19]).max()),air_ms=(a[:,29:31].sum(0)*5).tolist()))
    np.savez_compressed(out/'traces.tmp.npz',x=x,cmd=cmd.numpy(),push=events[:,:,:,:3].sum(2).numpy(),
                        ground=ground.numpy(),end=end.numpy(),fall=e.fall.numpy(),step=ck['step'],digest=digest)
    (out/'traces.tmp.npz').replace(target)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return target


if __name__=='__main__':
    import sys
    replay(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]))
