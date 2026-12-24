"""069 MuJoCo S0 suite, with 104's proprioception and control interface."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from env_058 import probe_seeds
from env_069 import Trial,TRANSFER
from env_103 import World,Policy
from tracking_104 import sample
from selection_066 import assess,describe


@torch.no_grad()
def case(job, capture=None, speed_filter=None, fixed_phase=False):
    weights,stage,seed,mirror,stop=job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net=Policy(width=weights['actor.0.bias'].numel()).eval()
    net.load_state_dict(weights)
    env=Trial(stage)
    env.start(seed,mirror)
    world=World(torch.zeros(1))
    world.fixed_phase=fixed_phase
    world.delayed=sample(env,world)
    world.sensors.up=world.delayed.rotation[:,2]
    world.sensors.v=world.sensors.local_speed(world.delayed)
    world.sensors.encoder=world.delayed.axle
    advance=env._advance
    def tick(a):
        if env.hw.ticks%5==4:
            world.delayed=sample(env,world)
        advance(a)
    env._advance=tick
    trace=[]
    for i,(raw,_,_,_) in enumerate(env.rows):
        if i%100==0 and stop.exists():
            raise InterruptedError('STOP')
        world.drive.tick=i*5
        world.drive.h=torch.tensor(env.leg_height,dtype=torch.float32)[None]
        world.drive.x=torch.tensor(env.x,dtype=torch.float32)[None]
        # 069 commands positive yaw to the right, 104 positive to the left.
        cmd=torch.tensor(raw*np.array([1.,-1.,1.,1.]),dtype=torch.float32)[None]
        if speed_filter is not None: cmd[0,0]=speed_filter(float(raw[0]))
        obs=world.observe(cmd)
        if capture is not None: capture.append(obs)
        action=net(obs)
        if i%4:
            action[:,2:]=world.old[:,2:]
        world.old=action
        _,_,done,info=env.advance(action[0].numpy())
        trace.append(info)
        if done:
            break
    return dict(seed=seed,mirror=mirror,case=env.name,fall=bool(trace[-1]['fall']),
                ticks=len(trace),**describe(trace,len(env.rows)))


def validate(net,stop,workers,streak):
    weights={k:v.detach().cpu() for k,v in net.state_dict().items()}
    jobs=[(weights,0,s,m,stop) for s in probe_seeds(0,600000) for m in (False,True)]
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(case,jobs))
        result=assess(rows)
        result['rows']=rows
        if not result['falls'] and streak>=7:
            checks=list(pool.map(case,[(weights,4,s,m,stop) for s,m in TRANSFER]))
            result.update(transfer_checks=checks,transfer_passed=not any(r['fall'] for r in checks))
    return result


if __name__=='__main__':
    import json,sys
    path=Path(sys.argv[1])
    weights=torch.load(path,map_location='cpu',weights_only=True)['model']
    net=Policy(width=weights['actor.0.bias'].numel())
    net.load_state_dict(weights)
    result=validate(net,path.parent/'STOP',4,0)
    print(len(result['rows']),result['falls'],result['validation_return'],len(json.dumps(result)))
