"""Paired nominal MuJoCo replay of S0 controllers. Positive yaw is left here."""
from pathlib import Path
import json
import numpy as np
import torch
import mujoco
from env_103 import World,Policy
from env_060 import motion_state
from env_066_fast import references
from full_leg_checkpoint import load
from full_leg_env import RATES,HOME
from replay_104 import suite,NAMES
import env_068,env_069

BASE=Path(__file__).parent
OUT=BASE/'results'/'104_tracking'


def rows(cmd):
    ref=HOME.copy()
    seg=0
    prev=ref
    for c in cmd:
        raw=c*np.array([1.,-1.,1.,1.])
        seg+=int(not np.array_equal(raw,prev))
        ref+=np.clip(raw-ref,-RATES,RATES)
        yield raw,ref.copy(),False,seg
        prev=raw


def sample(env,w):
    q=env.data.qpos
    rot=np.empty(9)
    mujoco.mju_quat2Mat(rot,q[3:7])
    def tensor(x):
        return torch.tensor(x,dtype=torch.float32).unsqueeze(0)
    return w.s._replace(xyz=tensor(q[:3]),rotation=tensor(rot.reshape(3,3)),
                        axle=tensor(q[np.asarray(env.axles)+1]),velocity=tensor(env.data.qvel[:12]))


@torch.no_grad()
def run(tag):
    torch.set_num_threads(1)
    if tag=='104':
        net=Policy()
        source=BASE/'runs/104_diff/contact100/step100.pt'
        trial=env_069.Trial
    else:
        mod=env_068 if tag=='068' else env_069
        net=mod.Policy()
        source=BASE/'runs'/f'{tag}_s4/s0/cold.pt'
        trial=mod.Trial
    ck=load(source)
    net.load_state_dict(ck['model'])
    net.eval()
    commands=suite(10)[0].numpy()
    results={}
    for j in range(7):
        torch.manual_seed(104901+j)
        env=trial(4)
        obs=env.start(600004)
        cmd=commands[:,j].astype(float)
        assert len(env.rows)>=len(cmd)
        env.rows=list(references(rows(cmd)))
        env.name=NAMES[j]
        if tag=='104':
            w=World(torch.zeros(1))
            w.delayed=sample(env,w)
            w.sensors.up=w.delayed.rotation[:,2]
            w.sensors.v=w.sensors.local_speed(w.delayed)
            w.sensors.encoder=w.delayed.axle
            advance=env._advance
            def tick(a):
                if env.hw.ticks%5==4:
                    w.delayed=sample(env,w)
                advance(a)
            env._advance=tick
        trace=[]
        for i,c in enumerate(cmd):
            if tag=='104':
                w.drive.tick=i*5
                w.drive.h=torch.tensor(env.leg_height,dtype=torch.float32)[None]
                w.drive.x=torch.tensor(env.x,dtype=torch.float32)[None]
                w.old=net(w.observe(torch.tensor(c,dtype=torch.float32)[None]))
                action=w.old[0].numpy()
            else:
                action=net(torch.from_numpy(obs)[None])[0].numpy()
            obs,_,done,info=env.advance(action)
            assert not info['push']
            s=motion_state(env)
            trace.append([s.v,-s.w,-info['legs'][:,1].mean(),s.roll,s.x,-s.y,s.pitch])
            if done:
                break
        a=np.array(trace)
        np.savez_compressed(OUT/f'{tag}_{NAMES[j]}.npz',actual=a,cmd=cmd[:len(a)])
        err=abs(a[:,:4]-cmd[:len(a)])
        item=dict(fall=info['fall'],seconds=len(a)/200,mae=err.mean(0).tolist())
        if not info['fall']:
            moving=np.abs(cmd[:,0])>0
            turning=np.abs(cmd[:,1])>0
            if moving.any():
                item.update(v_active=float(err[moving,0].mean()),v500=float(a[259,0]),
                            v_end=float(a[639:740,0].mean()))
            if turning.any():
                item.update(w_active=float(err[turning,1].mean()),w500=float(a[259,1]))
            if j==2:
                item['stop_mm']=1000*float(np.linalg.norm(a[739:,4:6]-a[739,4:6],axis=1).max())
        results[NAMES[j]]=item
        print(tag,NAMES[j],len(a),info['fall'],err.mean(0).round(3),flush=True)
    (OUT/f'{tag}.json').write_text(json.dumps(dict(step=ck.get('steps',ck.get('step')),cases=results),indent=2))


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run,('068','069','104')))
