"""Parallel on-policy PPO for the measured robot. Run from the project root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import time

if __name__ in ("__main__", "__mp_main__"):
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from hardware_profile import stick_step
from motion_sequences import sequence
from mujoco_env import WheelLeg3D
from wheel_leg import ACTION, OBS, SCALE


@lru_cache(maxsize=20)
def environment(hz,history,slope,bumps,adaptive=False,mass_kg=None):
    from mujoco_model import load_parameters
    params = load_parameters()
    params["adaptive"] = adaptive
    if mass_kg is not None:
        m = params["mass"]
        base = m["chassis_with_servos_kg"]+m["battery_kg"]+4*(m["crank_each_kg"]+m["rod_each_kg"])+2*m["wheel_each_kg"]
        for key in params["mass"]:
            params["mass"][key] *= mass_kg/base
        params["encoder_filter"] = True
    return WheelLeg3D(params,robust=True,hz=hz,history=history,slope_deg=slope,bumps=bumps)


def paired_target(slot,t,amplitude=800):
    """Adjacent slots share disturbances and swap left/right, not motor parameters."""
    pair = (slot%12)//2
    target = np.full(4,1000.)
    if not .5<=t<5.8:
        return target
    sign = (1 if slot%2 else -1)*(1 if t<3.2 else -1)
    if pair==1:
        target[2] += sign*800
    elif pair==2:
        target[3] += sign*amplitude
    elif pair==3:
        target[0] += sign*amplitude
    elif pair==4:
        target[0] += sign*amplitude
        target[3] += sign*520
    elif pair==5:
        target[0] += sign*520
        target[1] += 520 if t<3.2 else -520
    return target


def rollout(job):
    weights,std,hz,frames,stage,slot,seed,n,test,park,version,parking_gain,*extra = job
    adaptive = bool(extra and extra[0])
    expanded = len(extra)>1 and extra[1]
    rng = np.random.default_rng(seed)
    slope,bumps = 0,False
    if stage==2:
        slope = (0,2,-2)[slot%3]
    elif stage==3:
        slope = (0,0,2,-2,3,-3)[slot%6]
        bumps = slot%6==1
    travel = len(extra)>8 and extra[8]
    long_run = len(extra)>6 and extra[6]
    reward_only = len(extra)>7 and extra[7]
    coordinated = len(extra)>4 and extra[4] and not (len(extra)>5 and extra[5])
    paired = long_run or reward_only or (len(extra)>4 and extra[4])
    if paired:
        pair = (slot%12)//2
        seed -= slot%2
        rng = np.random.default_rng(seed)
        bumps = False
        slope = 0
        if stage>=2:
            slope = int(rng.choice([0,0,-2,2] if stage==2 else [0,0,-2,2,-3,3]))
            bumps = stage==3 and slope==0 and rng.random()<.5
    env = environment(hz,frames,slope,bumps,adaptive)
    env.set_motion_limits(expanded,len(extra)>2 and extra[2],coordinated,reward_only)
    if test and len(extra)>9:
        env.turn_boost_v = extra[9]
    script = sequence(seed,slot%2,hz) if long_run else None
    if version in ("v3","v4","v5") and not test:
        if stage==0:
            script[:] = 1000
            if pair>=2:
                sign = 1 if slot%2 else -1
                script[hz:5*hz,1] += sign*300
                script[6*hz:10*hz,1] -= sign*300
                if pair>=4:
                    script[11*hz:15*hz,0] += sign*480
        elif stage==1:
            script[:] = 1000 + np.rint(.75*(script-1000)).astype(int)
        if stage and (seed//12+pair)%2==0:
            for i in range(6*hz):
                script[i] = paired_target(slot,i/hz,800)
        if stage>=2:
            sign = 1 if slot%2 else -1
            start = hz*7
            drive = (0,520,-520)[(seed//12+pair)%3]
            if pair==5:
                drive = 0
                script[start:start+4*hz,2] = 1800
            script[start:start+4*hz,1] = 1000+drive
            script[start:start+4*hz,3] = 1000
            script[start:start+2*hz,0] = 1000+sign*(520 if drive else 800)
            script[start+2*hz:start+4*hz,0] = 1000-sign*(520 if drive else 800)
        if version in ("v4","v5") and pair==0:
            # Pure idle and drive/reverse with long braking windows at both bias signs.
            script[:] = 1000
            if (seed//12)%3:
                sign = 1 if slot%2 else -1
                script[2*hz:6*hz,1] += sign*800
                script[10*hz:14*hz,1] -= sign*800
    elif reward_only and long_run and not test and (seed//12+pair)%2==0:
        # Half of the rollouts start with a sustained doublet before random inputs.
        for i in range(6*hz):
            script[i] = paired_target(slot,i/hz,800)
    heading_tasks = env.heading_enabled or (len(extra)>3 and extra[3])
    env.park_odom = park
    env.parking_gain = parking_gain
    env.reward_version = version
    stand = slot<6 if test else stage==0 or slot%4==0
    if expanded and not test:
        stand = slot%4==0
    if paired:
        stand = pair<3
    env.task = "stand" if stand else "mixed"
    # Ramp receiver commands before mapping, as in ride::StickRamp.
    high = adaptive and stand and stage >= 1 and (slot == 4 if test else slot%12 == 4)
    sticks = np.full(4,1000.)
    target = sticks.copy()
    def reset():
        options = dict(filter_imu=True)
        if long_run:
            options["kick_at"] = rng.uniform(1.,15.)
            options["events"] = {int(hz*rng.uniform(2.,7.)):.02,int(hz*rng.uniform(9.,15.)):0.}
        if coordinated and not test:
            # Each pair sees identical gain, sometimes no wheel/leg assist.
            options["assist_fraction"] = rng.choice([0.,.5,1.,1.])
        if not long_run and adaptive and (pair%2 if paired else slot%2):
            options["events"] = {400:.02,900:0.}
        if stage==0:
            options.update(force=[0,0,0],friction=.8)
            if version=="v3":
                options.update(kg=0,bias=0,roll_bias=0,events={})
        elif stage==1:
            options.update(force=[0,0,0])
        if version in ("v4","v5") and not test and pair==0:
            options.update(kg=0,bias=(-3,0,3)[(seed//36)%3],roll_bias=0,force=[0,0,0],events={})
        sticks.fill(1000.)
        if adaptive:
            options["command"] = [0,0,.1,0]
        if test and not stand and not adaptive:
            options["command"] = [(-1)**slot*.12,.35*(-1)**(slot//2),.11,.05*(-1)**slot]
        obs,_ = env.reset(seed=int(rng.integers(2**31)),options=options)
        env.data.qvel[0],env.data.qvel[4] = rng.uniform(-.06,.06),rng.uniform(-.3,.3)
        return obs
    obs = reset()
    states = np.empty((n,len(obs)),np.float32)
    samples = np.empty((n,4),np.float32)
    masks = np.ones_like(samples)
    rewards,done = np.zeros(n,np.float32),np.zeros(n,bool)
    noise = rng.standard_normal(samples.shape).astype(np.float32)*std
    w,b,v,c,u,d = weights
    metrics = np.empty((n,7),np.float32) if travel and version!="v5" and not test else None
    errors = np.zeros(4)
    for i in range(n):
        if adaptive and (paired or high or not stand):
            if long_run:
                target[:] = script[i]
            elif paired:
                target[:] = paired_target(slot,env.age/hz,800 if test else (400,520,680,800)[stage])
                if pair==0 and not test and 1<=env.age/hz<5.8:
                    target[1] = 1520 if env.age/hz<3.2 else 480
                if pair==3 and stage==3 and not test and (seed//12)%2:
                    target[2] = 1800
            elif high:
                target[2] = 1800 if env.age >= hz else 1000
            elif heading_tasks and slot%12 in (3,5,9,10):
                target.fill(1000)
                t = env.age/hz
                if .5 <= t < 5.8:
                    sign = (1 if slot%2 else -1)*(1 if t<3.2 else -1)
                    if slot%12 in (3,9):
                        target[3] += sign*800
                        target[2] = 1254
                    else:
                        target[1] += sign*480
                        if t < 1.5:
                            target[0] += sign*520
            elif expanded and slot%12 in (1,2,3,5,6,7,9,10):
                # Balanced forward/reverse, full lean in both directions, then brake.
                target.fill(1000)
                t = env.age/hz
                if .5 <= t < 5.8:
                    sign = (1 if slot%2 else -1)*(1 if t<3.2 else -1)
                    amplitude = 800 if test else (420,600,740,800)[stage]
                    if slot%12 in (1,2,6,7):
                        target[1] += sign*amplitude
                    else:
                        target[3] += sign*amplitude
                        target[2] = 1254
                        if stage>=2:
                            target[1] += 300*sign
            elif test:
                target[:] = [1000+(-1)**(slot//2)*258,1000-(-1)**slot*618,1254,1000-(-1)**slot*254]
            elif env.age%(3*hz)==0:
                target[:] = 1000 if rng.random()<.2 else rng.integers(200,1801,4)
            sticks += stick_step(sticks,target,3200/hz,env.coordinated)
            obs = env.set_channels(np.rint(sticks))
        if test=="mask_moving_odom" and not stand:
            obs = obs.copy()
            obs[9::len(OBS)] = 0.
        states[i] = obs
        mean = u@np.tanh(v@np.tanh(w@obs+b)+c)+d
        samples[i] = mean if test else mean+noise[i]
        if env.age%(hz//50):
            masks[i,2:] = 0
        cmd = env.command
        obs,reward,failed,timeout,info = env.step(np.tanh(samples[i]))
        if version in ("v4","v5"):
            cmd = info["reference"]
        if metrics is not None:
            gyro = env.data.sensor("body_gyro").data
            roll,pitch = np.deg2rad([info["roll_deg"],info["pitch_deg"]])
            rate = -(gyro[2]*np.cos(roll)+gyro[1]*np.sin(roll))/np.cos(pitch)
            metrics[i] = (*cmd,rate,roll,env.leg_height.mean())
        done[i] = failed or timeout
        if not test and version=="v5" and len(extra)>10 and extra[10]:
            # A/B/C change only PPO training returns. Evaluation always uses full V5.
            if not failed:
                reward -= info["terms"][extra[10]]
        rewards[i] = reward/3.9
        if test:
            yaw_error = info["ground_rate"]-cmd[1] if version in ("v4","v5") else -env.data.sensor("body_gyro").data[2]-info["yaw_goal"]
            errors += np.square([info["body_speed_m_s"]-cmd[0],yaw_error,
                                 info["height_m"]-cmd[2],info["roll_deg"]-np.rad2deg(cmd[3])])
            if done[i] or i==n-1:
                return dict(slot=slot,stand=stand,slope=slope,bumps=bumps,seconds=(i+1)/hz,
                            completed=not failed,score=float(rewards.sum()/n),
                            drift=float(np.linalg.norm(env.data.qpos[:2])),rmse=np.sqrt(errors/(i+1)).tolist())
        if done[i]:
            obs = reset()
    batch = states,samples,masks,rewards,done,obs
    return batch+(metrics,) if metrics is not None else batch


def jobs(policy,stage,seed,n,count,test=False):
    weights = [x.detach().numpy() for x in policy.actor.parameters()]
    std = policy.log_std.detach().clamp(-3,0).exp().numpy()
    return [(weights,std,policy.hz,policy.history,stage,i,seed+i,n,test,getattr(policy,"park_odom",False),getattr(policy,"reward_version","v1"),getattr(policy,"parking_gain",None),getattr(policy,"adaptive",False),getattr(policy,"expanded",False),getattr(policy,"heading",False),getattr(policy,"heading_tasks",False),getattr(policy,"coordinated",False),getattr(policy,"baseline_coord",False),getattr(policy,"long_run",False),getattr(policy,"reward_only",False),getattr(policy,"travel",False),getattr(policy,"turn_boost_v",0.)) for i in range(count)]


def evaluate(pool,policy,seed,seconds):
    rows = list(pool.map(rollout,jobs(policy,3,seed,policy.hz*seconds,12,True)))
    report = {}
    for label,group in (("stand",rows[:6]),("mixed",rows[6:])):
        report[label] = dict(completed=sum(int(x["completed"]) for x in group),
                             seconds=float(np.mean([x["seconds"] for x in group])),
                             score=float(np.mean([x["score"] for x in group])),
                             rmse=np.mean([x["rmse"] for x in group],axis=0).tolist())
    return dict(**report,cases=rows)


def validation_progress(best, score, stale, patience):
    improved = score > best
    stale = 0 if improved else stale + 1
    return improved, stale, bool(patience and stale >= patience)


def main(args):
    if args.patience < 0 or args.validate < 1:
        raise ValueError("Expected nonnegative patience and positive validation interval")
    if args.omit and args.reward != "v5":
        raise ValueError("Ablations require v5")
    import torch
    from train_ppo import Policy
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    saved = torch.load(out/"latest.pt" if args.resume else args.init,map_location="cpu",weights_only=True)
    policy = Policy.from_checkpoint(saved,128,args.frames,args.hz)
    if args.reward in ("v4","v5"):
        if not (args.travel and args.reward_only and args.frames==2 and saved["config"].get("reward")==args.reward
                and saved["config"].get("origin")=="random" and (args.resume or saved["config"].get("phase")=="cold")):
            raise ValueError("v4/v5 require a fresh cold_tracking run with two frames and travel rewards")
    if args.reward=="v3":
        if not (args.travel and args.reward_only) or saved["config"].get("origin")!="random":
            raise ValueError("v3 needs a fresh cold_balance run and paired travel rewards")
        if not args.resume:
            # Reduced model measures pitch from equilibrium. MuJoCo observes about +0.045 rad there.
            with torch.no_grad():
                layer = policy.actor[0]
                layer.bias.sub_(layer.weight[:,::len(OBS)].sum(1)*(.045/.2))
                policy.critic.apply(lambda m: m.reset_parameters() if isinstance(m,torch.nn.Linear) else None)
    policy.park_odom = args.park_odom or policy.park_odom
    policy.reward_version = args.reward
    policy.adaptive = args.adaptive
    policy.expanded = args.expanded
    policy.heading = args.heading
    policy.coordinated = args.coordinated
    policy.long_run = args.long_sequences
    policy.travel = args.travel
    if args.travel:
        if not args.reward_only or not args.long_sequences or args.envs%2 or args.hz!=200:
            raise ValueError("Travel rewards require 200 Hz paired long reward-only runs")
        from reward import leg_return, mirror_bonus
        from mujoco_model import load_parameters
        arm = 500*load_parameters()["geometry"]["wheel_track_m"]
    policy.reward_only = args.reward_only
    if args.reward_only and (args.coordinated or not args.heading or not args.park_odom):
        raise ValueError("Reward-only requires heading and park odometry without coordination")
    if args.long_sequences and (not (args.coordinated or args.reward_only) or args.horizon!=18*args.hz):
        raise ValueError("Long sequences require paired 18 s rollouts")
    if args.coordinated and not args.heading:
        raise ValueError("Coordination requires --heading")
    if args.heading and not args.expanded:
        raise ValueError("Heading requires expanded commands")
    if args.expanded and (not args.adaptive or args.reward=="v1"):
        raise ValueError("Expanded training requires --adaptive and v2, v3, v4 or v5")
    optimizer = torch.optim.Adam(policy.parameters(),lr=8e-5,eps=1e-5)
    start,best = 0,-float("inf")
    if args.resume:
        if {"reward":"v1","park_odom":"False",**saved["config"]}!=config(args):
            raise ValueError("Resume requires matching job settings")
        start,best = saved["update"],saved["best"]
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
    else:
        if (out/"latest.pt").exists():
            raise ValueError("Use --resume or a new output directory")
        with torch.no_grad():
            policy.log_std.copy_(torch.tensor([-2.35,-2.65,-2.6,-2.6]))
    stale = saved.get("stale",0) if args.resume else 0
    if args.patience and stale >= args.patience:
        raise ValueError("This run has already reached early stopping")
    def save(name,extra):
        tmp = out/(name+".tmp")
        torch.save(dict(state_dict=policy.state_dict(),obs=OBS,action=ACTION,scale=SCALE.tolist(),
                        history=policy.history,hz=policy.hz,park_odom=policy.park_odom,parking_gain=policy.parking_gain,width=policy.width,update=step,
                        config=config(args),**extra),tmp)
        tmp.replace(out/name)
    size = args.envs*args.horizon
    begin = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for step in range(start+1,args.updates+1):
            stage = min(3,4*(step-1)//args.updates)
            train_jobs = jobs(policy,stage,args.seed+step*args.envs,args.horizon,args.envs)
            if args.omit:
                train_jobs = [job+(args.omit,) for job in train_jobs]
            batch = pool.map(rollout,train_jobs)
            obs,x,mask,r,done,last,*extras = [torch.from_numpy(np.stack(a)) for a in zip(*batch)]
            if args.travel and args.reward!="v5":
                r += mirror_bonus(extras[0],done,uniform_yaw=args.reward in ("v3","v4"))
            with torch.no_grad():
                previous_dist = policy.distribution(obs)
                old_log = previous_dist.log_prob(x)
                old = (mask*old_log).sum(-1)
                if args.travel and args.reward!="v5":
                    # A same-state antithetic baseline isolates the immediate leg reward.
                    sampled = x[...,2:]
                    reflected = 2*previous_dist.mean[...,2:]-sampled
                    leg_obs = obs
                    if args.reward=="v4":
                        # The policy sees receiver commands. Only the reward sees feasible travel.
                        leg_obs = obs[...,:14].clone()
                        leg_obs[...,12] = (extras[0][...,2]-.100)/.035
                        leg_obs[...,13] = extras[0][...,3]/.15
                    delta_leg = leg_return(leg_obs,sampled,arm)-leg_return(leg_obs,reflected,arm)
                    leg_adv = (delta_leg/.4).clamp(-3,3)*mask[...,2]
                    old_leg = old_log[...,2:].sum(-1).flatten()
                    leg_adv = leg_adv.flatten()
                values = policy.value(obs)
                next_value = policy.value(last)
                gamma,lam = .985**(50/args.hz),.95**(50/args.hz)
                adv = torch.empty_like(r)
                gae = torch.zeros_like(next_value)
                for t in reversed(range(args.horizon)):
                    live = (~done[:,t]).float()
                    delta = r[:,t]+gamma*live*next_value-values[:,t]
                    gae = delta+gamma*lam*live*gae
                    adv[:,t] = gae
                    next_value = values[:,t]
            returns = (values+adv).flatten()
            adv = ((adv-adv.mean())/(adv.std()+1e-8)).flatten()
            obs,x,mask,old = [a.flatten(0,1) for a in (obs,x,mask,old)]
            for _ in range(3):
                for idx in torch.randperm(size).split(512):
                    dist = policy.distribution(obs[idx])
                    log_prob = dist.log_prob(x[idx])
                    ratio = ((mask[idx]*log_prob).sum(-1)-old[idx]).exp()
                    actor = -torch.minimum(ratio*adv[idx],ratio.clamp(.85,1.15)*adv[idx]).mean()
                    loss = actor+.25*(policy.value(obs[idx])-returns[idx]).square().mean()
                    if args.travel and args.reward!="v5":
                        leg_ratio = (log_prob[:,2:].sum(-1)-old_leg[idx]).exp()
                        weight = {"v3":.22,"v4":.18}.get(args.reward,1.5)
                        loss -= weight*torch.minimum(leg_ratio*leg_adv[idx],
                                                 leg_ratio.clamp(.85,1.15)*leg_adv[idx]).mean()
                    if args.coordinated:
                        # Soft reference for the two leg heads on 50 Hz decisions.
                        x0 = obs[idx,:18]
                        active = (x0[:,11]==0) | (x0[:,10]==0)
                        ref = torch.stack(((.035*x0[:,12]-.010)/.025,
                                           .15*x0[:,13]/np.deg2rad(12)),dim=1)
                        loss += .45*((dist.mean[:,2:].tanh()-ref).square().sum(1)
                                     *mask[idx,2]*active).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
                    optimizer.step()
            row = dict(update=step,steps=step*size,stage=stage,reward=float(r.mean()),
                       resets=int(done.sum()),steps_s=round((step-start)*size/(time.monotonic()-begin),1))
            stop = False
            if step==1 or step%args.validate==0 or step==args.updates:
                report = evaluate(pool,policy,810000 if args.long_sequences else 800000,18 if args.long_sequences else 10 if args.reward=="v2" else 4)
                row["validation"] = {k:report[k] for k in ("stand","mixed")}
                score = sum(report[k]["score"] for k in ("stand","mixed"))
                if args.reward!="v1":
                    # Prefer completing both tasks before optimizing reward.
                    score += 3*sum(report[k]["completed"] for k in ("stand","mixed"))
                if args.reward in ("v4","v5"):
                    from check_neutral import selection_checks
                    checks = selection_checks(pool,policy,vibration=args.reward=="v5")
                    row["gates"] = checks
                    complete = sum(report[k]["completed"] for k in ("stand","mixed"))
                    # A failed gate cannot outrank an accepted checkpoint. Keep an
                    # explicit experimental fallback if no checkpoint qualifies.
                    rank = (complete+checks["completed"],-checks["violations"],score)
                    if not isinstance(best,tuple):
                        best = (-1,-1000,-float("inf"))
                    score = rank
                improved,stale,stop = validation_progress(best,score,stale,args.patience)
                row.update(improved=improved,stale=stale,early_stop=stop)
                if improved:
                    best = score
                    save("policy.pt",{"score":score,"qualified":score[:2]==(21,0)} if args.reward in ("v4","v5") else {"score":score})
            save("latest.pt",dict(best=best,stale=stale,rng=torch.get_rng_state(),optimizer=optimizer.state_dict()))
            print(json.dumps(row),flush=True)
            with (out/"training.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
            if stop:
                break
        winner = Policy.from_checkpoint(torch.load(out/"policy.pt",weights_only=True))
        original = Policy.from_checkpoint(torch.load(args.init,weights_only=True))
        original.reward_version = winner.reward_version = args.reward
        original.adaptive = winner.adaptive = args.adaptive
        original.expanded = winner.expanded = args.expanded
        original.heading_tasks = args.heading
        winner.heading = args.heading
        if args.coordinated:
            original.heading = True
            original.coordinated = winner.coordinated = True
            original.baseline_coord = False
        if args.reward_only:
            original.heading = True
            original.reward_only = winner.reward_only = True
        winner.long_run = original.long_run = args.long_sequences
        report = {name:evaluate(pool,p,910000 if args.long_sequences else 900000,18 if args.long_sequences else 10) for name,p in (("initial",original),("selected",winner))}
        (out/"heldout.json").write_text(json.dumps(report,indent=2),encoding="utf8")


def config(args):
    return dict({"origin":"random"} if args.reward in ("v3","v4","v5") else {},**{k:str(v) for k,v in vars(args).items() if k not in ("workers","resume","out") and (k not in ("patience","omit") or v) and (k not in ("adaptive","expanded","heading","coordinated","long_sequences","reward_only","travel") or v)})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=Path("sim/runs/curriculum_v1"))
    cli.add_argument("--init",type=Path,default=Path("sim/results/006_20261216_041011_robust_w128/policy.pt"))
    cli.add_argument("--reward",choices=("v1","v2","v3","v4","v5"),default="v1")
    cli.add_argument("--park-odom",action="store_true")
    cli.add_argument("--adaptive",action="store_true")
    cli.add_argument("--expanded",action="store_true")
    cli.add_argument("--heading",action="store_true")
    cli.add_argument("--travel",action="store_true")
    cli.add_argument("--reward-only",action="store_true")
    cli.add_argument("--coordinated",action="store_true")
    cli.add_argument("--long-sequences",action="store_true")
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--patience",type=int,default=0,help="Stop after N validations without a new best (0 disables)")
    cli.add_argument("--omit",choices=("wheel_ripple","curvature"),default="",help="Omit a term in v5 PPO training only")
    for key,value in dict(envs=10,workers=10,horizon=1000,updates=100,validate=10,frames=8,hz=200,seed=42).items():
        cli.add_argument("--"+key,type=int,default=value)
    main(cli.parse_args())
