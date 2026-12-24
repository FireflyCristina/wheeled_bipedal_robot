"""Distil only the actor. Full-history teacher labels actual MuJoCo trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from curriculum import environment, paired_target
import numpy as np
from hardware_profile import stick_step
from motion_sequences import sequence

OUT = Path("sim/runs/s3_actor")
TEACHER = Path("sim/runs/parking_v3/heldout/policy.pt")
HISTORY, WIDTH = 2,32


def path(slot,t,seed):
    # Continuous receiver travel with explicit start, reverse and brake transitions.
    sign = (-1)**slot
    if slot%12==4 and .6<=t<6.5:
        return [1000,1000,1800,1000]
    if slot%4==0 or t<.6 or t>=6.5:
        return [1000]*4
    if slot%4==1:
        return [1000,1000+sign*(-570 if t<3 else 490),1000,1000]
    phase = (seed%17)*.23
    a = 2*np.pi*t
    return 1000+np.array([420*np.sin(.23*a+phase),-sign*640*np.sin(.16*a),
                          360*np.cos(.25*a+phase),340*np.sin(.3*a)])


def drive(job):
    weights,slot,seed,collect,adaptive,*flags = job
    expanded = bool(flags and flags[0])
    coordinated = len(flags)>2 and flags[2]
    w,b,v,c,u,d = weights
    hz = 200
    long_run = len(flags)>3 and flags[3]
    paired = coordinated or long_run or (len(flags)>4 and flags[4])
    scenario = slot//2 if paired else slot
    if paired:
        seed -= slot%2
    slope = (0,2,-2,0,3,-3)[(scenario+(scenario//6 if paired else 0))%6]
    env = environment(hz,8,slope,scenario%6==3 and not slope,adaptive)
    env.set_motion_limits(expanded,len(flags)>1 and flags[1],coordinated)
    if not collect and len(flags)>5:
        env.turn_boost_v = flags[5]
    env.park_odom,env.parking_gain,env.reward_version = True,1.,"v2"
    events = {400:.02,1200:0.} if adaptive and scenario%2 else {}
    obs,_ = env.reset(seed=seed,options=dict(command=[0,0,.1,0],filter_imu=True,events=events,
                  kick_at=1.8,duration=.1,force=[(-1)**scenario*(.6+.3*(scenario%3)),0.,0.]))
    rng = np.random.default_rng(seed)
    env.data.qvel[0],env.data.qvel[4] = rng.uniform(-.08,.08),rng.uniform(-.4,.4)
    states,errors,tail = [],[],[]
    trace = []
    peak = 0.
    sticks = np.full(4,1000.)
    script = sequence(seed,slot%2,hz) if long_run else None
    steps = len(script) if script is not None else 10*hz
    for i in range(steps):
        if script is not None:
            target = script[i]
        elif i%4==0:
            target = np.asarray(path(slot,i/hz,seed))
            if paired:
                target = paired_target(slot,i/hz,520 if collect and slot>=12 else 800)
                if collect and slot>=12 and slot%12<2 and 1<=i/hz<5.8:
                    target[1] = 1520 if i/hz<3.2 else 480
            elif expanded and .6<=i/hz<6.5 and slot%4 in (1,2):
                delta = 800*(1 if i/hz<3.4 else -1)*(-1)**(slot//4)
                target = np.array([1000,1000+delta,1000,1000] if slot%4==1 else
                                  [1000,1000,1254,1000+delta])
        sticks += stick_step(sticks,target,16,coordinated)
        obs = env.set_channels(np.rint(sticks))
        if collect:
            states.append(obs)
        x = obs[:w.shape[1]]
        action = np.tanh(u@np.tanh(v@np.tanh(w@x+b)+c)+d)
        if collect:
            action += rng.normal(0,[.055,.035,.025,.025])
        obs,_,failed,_,info = env.step(action)
        if failed:
            break
        cmd = env.command
        if long_run and not collect:
            trace.append((cmd[0],info["body_speed_m_s"]))
        errors.append([info["body_speed_m_s"]-cmd[0],-env.data.sensor("body_gyro").data[2]-info["yaw_goal"],
                       info["height_m"]-cmd[2],info["roll_deg"]-np.rad2deg(cmd[3])])
        peak = max(peak,abs(info["pitch_deg"]))
        if i>=steps-2*hz:
            tail.append(info["body_speed_m_s"])
    if collect:
        return np.stack(states)
    return dict(slot=slot,seed=seed,slope=slope,seconds=(i+1)/hz,completed=not failed,
                **(dict(transients=tracking_windows(trace,hz)) if trace else {}),
                rmse=np.sqrt(np.mean(np.square(errors),axis=0)).tolist(),peak_pitch_deg=peak,
                end_offset_m=float(np.linalg.norm(env.data.qpos[:2]-env.anchor)),
                final_speed_rms=float(np.sqrt(np.mean(np.square(tail)))) if tail else None)


def tracking_windows(trace,hz):
    """Statistics by time since the *ramped longitudinal command* last changed."""
    goal,actual = np.asarray(trace).T
    ticks = np.arange(len(goal))
    elapsed = (ticks-np.maximum.accumulate(np.where(np.diff(goal,prepend=0.)!=0,ticks,0)))/hz
    error = actual-goal
    steady = elapsed>=1.
    result = {}
    for name,mask in (("all",ticks>=0),("transition",~steady),
                      ("held_drive",steady & (goal!=0)),("held_zero",steady & (goal==0))):
        result[name] = dict(n=int(mask.sum()),sse=float(error[mask]@error[mask]))
    # Sensitivity only: the exact mechanical acceleration bound has not been measured.
    for accel in (.4,.8,1.2):
        ref = 0.
        sse = 0.
        for target,measured in trace:
            ref += min(accel/hz,max(-accel/hz,target-ref))
            sse += (measured-ref)**2
        result[f"slew_{accel}"] = dict(n=len(goal),sse=float(sse))
    return result


def as_numpy(model):
    return [p.detach().numpy() for p in model.actor.parameters()]


def evaluate(pool,model,adaptive,expanded=False,heading=False,coordinated=False,reward_only=False):
    weights = as_numpy(model)
    cases = list(pool.map(drive,[(weights,i,240000+i,False,adaptive,expanded,heading,coordinated,False,reward_only) for i in range(12)]))
    return dict(completed=sum(int(x["completed"]) for x in cases),
                mean_seconds=np.mean([x["seconds"] for x in cases]),
                rmse=np.mean([x["rmse"] for x in cases],axis=0).tolist(),
                offset_m=np.mean([x["end_offset_m"] for x in cases]),cases=cases)


def main():
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--adaptive",action="store_true")
    cli.add_argument("--source",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    adaptive = args.adaptive
    out = args.out or (Path("sim/runs/adaptive_s3") if adaptive else OUT)
    source = args.source or (Path("sim/runs/adaptive_teacher/policy.pt") if adaptive else TEACHER)
    if source.resolve() == (out/"policy.pt").resolve():
        raise ValueError("Student output would overwrite teacher")
    import torch
    from train_ppo import Policy,OBS,SCALE,ACTION
    torch.set_num_threads(3)
    torch.manual_seed(183)
    out.mkdir(exist_ok=True,parents=True)
    checkpoint = torch.load(source,map_location="cpu",weights_only=True)
    expanded = checkpoint["config"].get("expanded")=="True"
    heading = checkpoint["config"].get("heading")=="True"
    coordinated = checkpoint["config"].get("coordinated")=="True"
    long_run = checkpoint["config"].get("long_sequences")=="True"
    reward_only = checkpoint["config"].get("reward_only")=="True"
    if reward_only and (coordinated or not heading or not adaptive):
        raise ValueError("Reward-only distillation requires the third-round adaptive heading profile")
    teacher = Policy.from_checkpoint(checkpoint)
    weights = as_numpy(teacher)
    with ProcessPoolExecutor(max_workers=10) as pool:
        data = list(pool.map(drive,[(weights,i,130000+i,True,adaptive,expanded,heading,coordinated,long_run and i>=12,reward_only) for i in range(30)]))
        width = teacher.history*len(OBS)
        x = torch.from_numpy(np.concatenate(data[:26])[:,:width])
        dev = torch.from_numpy(np.concatenate(data[26:])[:,:width])
        print("samples",len(x),len(dev),flush=True)
        student = Policy(WIDTH,HISTORY,200)
        student.park_odom,student.parking_gain,student.reward_version = True,1.,"v2"
        opt = torch.optim.AdamW(student.actor.parameters(),lr=.003)
        n = len(OBS)*HISTORY
        with torch.no_grad():
            labels = teacher(x)
            targets = teacher(dev)
        v5 = checkpoint["config"].get("reward")=="v5"
        v4 = v5 or checkpoint["config"].get("reward")=="v4"
        best = float("inf")
        ranking = None
        results = []
        for epoch in range(80):
            if epoch in (45,68):
                opt.param_groups[0]["lr"] *= .3
            for ix in torch.randperm(len(x)).split(768):
                obs = x[ix]
                # Also learn local feedback around states, including sensor errors.
                noisy = obs+.025*torch.randn_like(obs)
                with torch.no_grad():
                    y = torch.cat([labels[ix],teacher(noisy)])
                pred = student(torch.cat([obs,noisy])[:,:n])
                loss = ((pred-y).square()*torch.tensor([3.,2.,1.,1.])).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                rmse = ((student(dev[:,:n])-targets).square().mean(0)).sqrt()
                score = float(rmse.sum())
                if v4:
                    if epoch+1 not in (30,55,70,80):
                        continue
                    from check_neutral import selection_checks
                    check = selection_checks(pool,student,vibration=v5)
                    result = evaluate(pool,student,adaptive,expanded,heading,coordinated,reward_only)
                    rank = (check["completed"]+result["completed"],-check["violations"],-score)
                    results.append(dict(epoch=epoch+1,checks=check,task_completed=result["completed"],rmse=score))
                    (out/"selection.json").write_text(json.dumps(results,indent=2))
                else:
                    rank = (-score,)
                if ranking is None or rank>ranking:
                    ranking = rank
                    best = score
                    torch.save(dict(state_dict=student.state_dict(),width=WIDTH,history=HISTORY,hz=200,
                           obs=OBS,action=ACTION,scale=SCALE.tolist(),parking_gain=1.,park_odom=True,
                           config=dict(reward=checkpoint["config"]["reward"],travel=checkpoint["config"].get("travel","False"),expanded=str(expanded),heading=str(heading),coordinated=str(coordinated),long_sequences=str(long_run),reward_only=str(reward_only)),actor_only=True,epoch=epoch+1,
                           qualified=(rank[:2]==(21,0) if v4 else None),adaptive=adaptive,samples=len(x),validation=len(dev),validation_rmse=rmse.tolist()),out/"policy.pt")
        model = Policy.from_checkpoint(torch.load(out/"policy.pt",weights_only=True))
        print("best sum rmse",best,flush=True)
        report = {}
        for name,net in (("teacher",teacher),("student",model)):
            report[name] = evaluate(pool,net,adaptive,expanded,heading,coordinated,reward_only)
            print(name,report[name]["completed"],report[name]["rmse"],flush=True)
            (out/"paired.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
