"""Train and compare a joint wheel/leg policy. Run from the project root."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from wheel_leg import ACTION, OBS, SCALE, WheelLegBatch


class Policy(nn.Module):
    def __init__(self,width=64,history=1,hz=50):
        super().__init__()
        self.history,self.hz = history,hz
        self.width = width
        self.actor = nn.Sequential(nn.Linear(len(OBS)*history,width),nn.Tanh(),
                                   nn.Linear(width,width),nn.Tanh(),nn.Linear(width,len(ACTION)))
        self.critic = nn.Sequential(nn.Linear(len(OBS)*history,width),nn.Tanh(),
                                    nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        self.log_std = nn.Parameter(torch.full((len(ACTION),),-.95))

    @classmethod
    def from_checkpoint(cls, checkpoint, width=None, history=None, hz=None):
        if checkpoint["obs"]!=OBS or checkpoint["action"]!=ACTION or not np.array_equal(
                np.asarray(checkpoint["scale"],dtype=np.float32),SCALE):
            raise ValueError("incompatible policy interface")
        state = checkpoint["state_dict"]
        old = state["actor.0.weight"].shape[0]
        width = old if width is None else width
        if width<old:
            raise ValueError("cannot narrow an existing policy")
        frames = checkpoint.get("history",1)
        history = frames if history is None else history
        hz = checkpoint.get("hz",50) if hz is None else hz
        if history<frames:
            raise ValueError("cannot discard history")
        model = cls(old,frames,hz)
        model.load_state_dict(state)
        model.variant = checkpoint.get("config",{}).get("variant")
        model.reward_version = checkpoint.get("config",{}).get("reward","v1")
        model.parking_gain = checkpoint.get("parking_gain")
        model.park_odom = checkpoint.get("park_odom",False)
        if width==old and frames==history:
            return model
        # Keep the rollout RNG identical to the narrow baseline. Extra units
        # start with random inputs but initially contribute zero to old outputs.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            wide = cls(width,history,hz)
            wide.reward_version = model.reward_version
            wide.parking_gain = model.parking_gain
            wide.park_odom = model.park_odom
            wide.log_std.copy_(model.log_std)
            for src,dst in ((model.actor,wide.actor),(model.critic,wide.critic)):
                for i in (0,2,4):
                    rows,cols = src[i].weight.shape
                    dst[i].weight[:rows,:cols].copy_(src[i].weight)
                    dst[i].weight[:rows,cols:].zero_()
                    dst[i].bias[:rows].copy_(src[i].bias)
            x = torch.randn(256,len(OBS)*history)
            original = x[:,:len(OBS)*frames]
            torch.testing.assert_close(wide(x),model(original),atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(wide.value(x),model.value(original),atol=1e-6,rtol=1e-5)
        return wide

    def distribution(self, observation):
        return Normal(self.actor(observation), self.action_std())

    def action_std(self):
        return self.log_std.clamp(-6 if getattr(self,"variant",None)=="F" else -3,0).exp()

    def value(self, observation):
        return self.critic(observation).squeeze(-1)

    def forward(self, observation):
        return self.actor(observation).tanh()


@torch.no_grad()
def evaluate(policy, seed, task, n=64):
    env = WheelLegBatch(n,seed=seed,task=task,auto_reset=False)
    obs = env.observe()
    active = np.ones(n,dtype=bool)
    survived = np.zeros(n,dtype=bool)
    reward_sum = np.zeros(n)
    count = 0
    squares = np.zeros(5)
    stationary_count = 0
    stationary_odometry_squared = 0.
    for _ in range(env.steps):
        action = env.baseline(obs) if policy is None else policy(torch.from_numpy(obs)).numpy()
        obs,reward,done,info = env.step(action)
        reward_sum += reward*active
        count += active.sum()
        errors = np.column_stack([info[k] for k in ("pitch","speed_error","yaw_error","height_error","roll_error")])
        squares += np.square(errors[active]).sum(axis=0)
        stationary = active & info["still"]
        stationary_count += stationary.sum()
        stationary_odometry_squared += np.square(info["odom"][stationary]).sum()
        survived |= active & info["timeout"] & ~info["fallen"]
        active &= ~done
        if not active.any():
            break
    pitch,velocity,yaw,height,roll = np.sqrt(squares/max(count,1))
    return dict(episodes=n,survived=int(survived.sum()), reward=float(reward_sum.mean()),
                pitch_rmse_deg=float(np.rad2deg(pitch)), speed_rmse_m_s=float(velocity),
                yaw_rmse_rad_s=float(yaw), height_rmse_mm=float(height*1000),
                roll_rmse_deg=float(np.rad2deg(roll)),
                stationary_odometry_rmse_mm=float(1000*np.sqrt(stationary_odometry_squared/
                                                               max(stationary_count,1))))


def warm_start(policy, rng):
    """Fit the classical controller on a broad observable state distribution."""
    env = WheelLegBatch(4096,seed=813)
    obs = env.observe()
    obs[:,0:2] += rng.uniform(-1.4,1.4,(len(obs),2))
    obs[:,4:7] += rng.uniform(-1.2,1.2,(len(obs),3))
    source = torch.from_numpy(obs)
    target = torch.from_numpy(env.baseline(obs))
    opt = torch.optim.Adam(policy.actor.parameters(),lr=.002)
    for _ in range(500):
        i = rng.integers(0,len(obs),256)
        loss = (policy(source[i])-target[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    detailed = args.backend=="mujoco"
    if detailed:
        from mujoco_training import DetailedBatch, detailed_evaluate
        env = DetailedBatch(args.envs,seed=args.seed,robust=args.robust)
    else:
        env = WheelLegBatch(args.envs,seed=args.seed)
    obs = torch.from_numpy(env.observe())
    if detailed:
        checkpoint = torch.load(args.init,weights_only=True,map_location="cpu")
        if checkpoint.get("history",1)!=1 or checkpoint.get("hz",50)!=50:
            raise ValueError("Use curriculum.py for stacked or multi-rate policies")
        policy = Policy.from_checkpoint(checkpoint,args.width)
    else:
        policy = Policy(args.width or 64)
        if not args.cold_start:
            warm_start(policy,rng)
    opt = torch.optim.Adam(policy.parameters(),lr=3e-4,eps=1e-5)
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    rows = {"width":policy.width,"baseline":{}, "warm_start":{}, "checkpoints":[]}
    for task in ("stand","mixed"):
        if detailed:
            rows["warm_start"][task] = detailed_evaluate(policy,args.seed+101,task,n=3,horizon=200,robust=args.robust)
        else:
            rows["baseline"][task] = evaluate(None,args.seed+101,task)
            rows["warm_start"][task] = evaluate(policy,args.seed+101,task)
    print(json.dumps({k:v for k,v in rows.items() if k!="checkpoints"}),flush=True)
    best_reward = -np.inf
    for update in range(1,args.updates+1):
        observations, samples, old_logs, rewards, dones, values = [],[],[],[],[],[]
        with torch.no_grad():
            for _ in range(args.horizon):
                distribution = policy.distribution(obs)
                sample = distribution.sample()
                new_obs,reward,done,_ = env.step(sample.tanh().numpy())
                observations.append(obs)
                samples.append(sample)
                old_logs.append(distribution.log_prob(sample).sum(-1))
                rewards.append(torch.from_numpy(reward))
                dones.append(torch.from_numpy(done).float())
                values.append(policy.value(obs))
                obs = torch.from_numpy(new_obs)
            advantage = torch.empty((args.horizon,args.envs))
            next_value = policy.value(obs)
            estimate = torch.zeros(args.envs)
            for t in reversed(range(args.horizon)):
                live = 1-dones[t]
                delta = rewards[t]+.985*live*next_value-values[t]
                estimate = delta+.985*.95*live*estimate
                advantage[t] = estimate
                next_value = values[t]
        target = (advantage+torch.stack(values)).flatten()
        advantage = advantage.flatten()
        advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
        observations, samples, old_logs = map(torch.cat,(observations,samples,old_logs))
        for _ in range(4):
            for i in torch.randperm(len(target)).split(512):
                distribution = policy.distribution(observations[i])
                # The tanh Jacobian cancels in the likelihood ratio for the same action.
                ratio = (distribution.log_prob(samples[i]).sum(-1)-old_logs[i]).exp()
                actor_loss = -torch.minimum(ratio*advantage[i],ratio.clamp(.8,1.2)*advantage[i]).mean()
                value_loss = .5*(policy.value(observations[i])-target[i]).square().mean()
                loss = actor_loss + .5*value_loss - .002*distribution.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(),.5)
                opt.step()
        if update%args.eval_every==0 or update==args.updates:
            score = {task:(detailed_evaluate(policy,args.seed+101,task,n=3,horizon=200,robust=args.robust) if detailed
                           else evaluate(policy,args.seed+101,task)) for task in ("stand","mixed")}
            rows["checkpoints"].append({"update":update,"transitions":update*args.envs*args.horizon,**score})
            print(json.dumps(rows["checkpoints"][-1]),flush=True)
            score_key = "score" if detailed else "reward"
            selection_score = (score["stand"][score_key]+score["mixed"][score_key])/2 if detailed else score["mixed"][score_key]
            if selection_score>best_reward:
                best_reward = selection_score
                rows["selected_update"] = update
                torch.save({"state_dict":policy.state_dict(),"width":policy.width,"obs":OBS,"scale":SCALE.tolist(),
                            "action":ACTION,"update":update,"backend":args.backend,"robust":args.robust},out/"policy.pt")
            (out/"validation.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    saved = torch.load(out/"policy.pt",weights_only=True)
    policy.load_state_dict(saved["state_dict"])
    if detailed:
        previous = Policy.from_checkpoint(checkpoint)
        report = {method:{task:detailed_evaluate(p,args.seed+917,task,n=6,horizon=500,robust=args.robust)
                          for task in ("stand","mixed")}
                  for method,p in (("previous",previous),("ppo",policy))}
    else:
        report = {method:{task:evaluate(p,args.seed+917,task) for task in ("stand","mixed")}
                  for method,p in (("baseline",None),("ppo",policy))}
    (out/"heldout.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("heldout",json.dumps(report),flush=True)


def evaluate_saved(args):
    torch.set_num_threads(2)
    out = Path(args.out)
    checkpoint = torch.load(out/"policy.pt",weights_only=True)
    if checkpoint["obs"] != OBS or checkpoint["action"] != ACTION:
        raise ValueError("incompatible policy interface")
    policy = Policy.from_checkpoint(checkpoint)
    policy.eval()
    report = {method:{task:evaluate(p,args.seed+917,task,n=128) for task in ("stand","mixed","push")}
              for method,p in (("baseline",None),("ppo",policy))}
    (out/"heldout-paired.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs",type=int,default=64)
    parser.add_argument("--horizon",type=int,default=64)
    parser.add_argument("--updates",type=int,default=80)
    parser.add_argument("--eval-every",type=int,default=20)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",default=None)
    parser.add_argument("--cold-start",action="store_true")
    parser.add_argument("--evaluate",action="store_true")
    parser.add_argument("--backend",choices=("reduced","mujoco"),default="reduced")
    parser.add_argument("--init",default="sim/results/001_20261216_030137_ppo_v1/policy.pt")
    parser.add_argument("--robust",action="store_true",help="Train with trace replay, slopes and pushes")
    parser.add_argument("--width",type=int,choices=(64,96,128))
    args = parser.parse_args()
    if args.width and args.out is None:
        prefix = "robust" if args.robust else args.backend
        args.out = f"sim/runs/{prefix}_w{args.width}"
    if args.robust:
        if args.backend!="mujoco":
            parser.error("--robust needs --backend mujoco")
        if args.out is None:
            args.out = "sim/runs/robust_v1"
    if args.out is None:
        args.out = "sim/runs/mujoco_v2" if args.backend=="mujoco" else "sim/runs/ppo_v1"
    if args.evaluate:
        if args.backend=="mujoco":
            parser.error("MuJoCo held-out evaluation is included at the end of training")
        evaluate_saved(args)
    else:
        train(args)
