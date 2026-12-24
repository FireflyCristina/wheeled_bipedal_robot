"""Four-axis tracking on unseen trajectories. No privileged data in controller inputs."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from curriculum import environment
from distill_s3 import OUT


def trial(job):
    weights,i,adaptive,out,expanded,heading,coordinated,*boost = job
    w,b,v,c,u,d = weights
    slope = (0,0,2,-2,3,-3)[i%6]
    env = environment(200,2,slope,i%6==1,adaptive)
    env.set_motion_limits(expanded,heading,coordinated)
    if boost:
        env.turn_boost_v = boost[0]
    env.parking_gain,env.park_odom,env.reward_version = 1.,True,"v2"
    pos = env.data
    obs,_ = env.reset(seed=370000+i,options=dict(command=[0,0,.1,0],filter_imu=True,
        kick_at=4.1,duration=.1,force=[1. if i%2 else -1.,.5,0.]))
    records,errors = [],[]
    peak = 0.
    travel = 0.
    for tick in range(2000):
        t = tick/200
        if tick%4==0:
            rc = np.full(4,1000)
            if .5<=t<8:
                signs = np.array([1-2*(i>>k&1) for k in range(4)])
                magnitude = [330,505,260,210] if i<6 else [610,730,650,580]
                ch = signs*magnitude*np.cos(t*np.array([1.2,1.7,.9,1.5])+i*.4)
                rc += np.rint(np.sign(ch)*(70+.90*np.abs(ch))).astype(int)
            obs = env.set_channels(rc)
        x = obs[:w.shape[1]]
        action = np.tanh(u@np.tanh(v@np.tanh(w@x+b)+c)+d)
        raw = [env.pitch_est,-env.hw.gyro[1],env.roll_est,env.hw.gyro[0],-env.hw.gyro[2],
               *env.hw.omega[::-1],*env.leg_height,env.odom]
        if adaptive:
            raw[:3] = [env.pitch_est+env.adaptive.bias-env.adaptive.trim,env.pitch_rate,
                       env.roll_est+env.adaptive.roll_bias]
        if heading:
            trim = env.adaptive.trim
            steering = env.hold.volts.value if not env.command[1] else 0.
        before = env.odom
        if heading:
            raw[-1] = travel
        obs,_,failed,_,info = env.step(action)
        travel += env.odom-before
        if i==0:
            extra = [trim,steering+env.turn_extra] if heading else []
            if coordinated:
                extra[1] += env.coord.out[0]
                extra.extend(env.coord.out[1:])
            records.append([*raw,*rc,*env.previous,*extra])
        peak = max(peak,abs(info["pitch_deg"]))
        if all(abs(rc-1000)>35):
            cmd = env.command
            errors.append([info["body_speed_m_s"]-cmd[0],-pos.sensor("body_gyro").data[2]-info["yaw_goal"],
                           1000*(info["height_m"]-cmd[2]),info["roll_deg"]-np.rad2deg(cmd[3])])
        if failed:
            break
    if records:
        np.savetxt(out/"replay.txt",records,fmt="%.10g")
    return dict(slot=i,slope=slope,ridges=i%6==1,completed=not failed,seconds=(tick+1)/200,
                active=len(errors),peak_pitch_deg=peak,
                rmse=np.sqrt(np.mean(np.square(errors),axis=0)).tolist() if errors else None)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--boost",type=float,default=0.)
    cli.add_argument("--adaptive",action="store_true")
    from pathlib import Path
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    adaptive = args.adaptive
    out = args.out or (OUT.parent/"adaptive_s3" if adaptive else OUT)
    import torch
    from train_ppo import Policy
    torch.set_num_threads(1)
    saved = torch.load(out/"policy.pt",weights_only=True)
    expanded = saved["config"].get("expanded")=="True"
    heading = saved["config"].get("heading")=="True"
    coordinated = saved["config"].get("coordinated")=="True"
    if args.boost and (coordinated or not heading or not adaptive):
        cli.error("Use --boost with the adaptive unassisted heading actor")
    model = Policy.from_checkpoint(saved)
    weights = [p.detach().numpy() for p in model.actor.parameters()]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(trial,[(weights,i,adaptive,out,expanded,heading,coordinated,args.boost) for i in range(12)]))
    (out/"four-axis.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    for group in (rows[:6],rows[6:]):
        print(sum(r["completed"] for r in group),np.mean([r["rmse"] for r in group if r["active"]],axis=0))
