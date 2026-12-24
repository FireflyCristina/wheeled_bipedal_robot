"""Mixed-rate PPO with conditional Gaussian exploration of leg travel."""
import math
import numpy as np
import torch
from torch.distributions import Normal
import ppo_067 as base

PERIOD = base.PERIOD
NOISE = base.NOISE
RHO = math.exp(-.020/.100)
INNOVATION = math.sqrt(1-RHO**2)
GAMMA, LAMBDA = .998, .993
BATCH, PASSES = 512, 2
TARGET_KL = .015


def conditional(mean,previous,previous_action):
    # Previous *unclipped* sample. Recompute its mean under each new policy.
    loc = mean.clone()
    loc[...,4:] += RHO*(previous_action[...,4:]-previous[...,4:])
    sd = NOISE.clone()
    sd[4:] *= INNOVATION
    return Normal(loc,sd)


def gae(r,v):
    out = np.empty(len(r),np.float32)
    tail = future = 0.
    for i in range(len(r)-1,-1,-1):
        delta = base.VALUE_SCALE*r[i]+GAMMA*future-v[i]
        tail = delta+GAMMA*LAMBDA*tail
        out[i],future = tail,v[i]
    return torch.from_numpy(out)


@torch.no_grad()
def episode(env,net,seed,mirror,training):
    obs = env.start(seed,mirror)
    samples,trace = [],[]
    prev = None
    while True:
        x = torch.from_numpy(obs)
        mean = net(x[None])[0]
        decision = env.age%PERIOD==0
        a = mean.clone()
        if training:
            if decision:
                dist = Normal(mean,NOISE) if prev is None else conditional(mean,*prev)
                a = dist.sample()
                logp = dist.log_prob(a).sum()
                prev = mean,a
            else:
                dist = Normal(mean[:2],NOISE[:2])
                a[:2] = dist.sample()
                logp = dist.log_prob(a[:2]).sum()
        if not decision:
            a[2:] = torch.as_tensor(env.held)
        obs,r,done,info = env.advance(a.numpy())
        if training:
            samples.append((x,a,logp,net.critic(x[None]).item(),r,decision,mean))
        trace.append(info)
        if done:
            return samples,trace


def distribution(net,x,a,i,correlated):
    mean = net(x[i])
    loc = mean.clone()
    sd = NOISE.expand_as(mean).clone()
    mask = correlated[i]
    if mask.any():
        j = i[mask]-PERIOD
        loc[mask,4:] += RHO*(a[j,4:]-net(x[j])[:,4:])
        sd[mask,4:] *= INNOVATION
    return Normal(loc,sd)


def log_prob(dist,a,decision):
    p = dist.log_prob(a)
    return p[:,:2].sum(1)+decision*p[:,2:].sum(1)


class Policy(base.Policy):
    actor_lr, critic_lr = 3e-5,1e-3
    cold_observer = True

    @staticmethod
    def cold_stage(out,state,args,pool):
        return base.cold_stage(out,state,args,pool,factory=Policy)

    @staticmethod
    def advantages(samples):
        x,a,logp,v,r,decision,mu = zip(*samples)
        adv = gae(r,v)
        d = torch.tensor(decision)
        corr = d.clone()
        corr[0] = False
        return (torch.stack(x),torch.stack(a),torch.stack(logp),adv,torch.tensor(v)+adv,
                d,corr,torch.tensor(r,dtype=torch.float32),torch.stack(mu))

    def ppo_update(self,opt,batch):
        x,a,old,adv,target,d,corr,r,mu = [torch.cat(col) for col in zip(*batch)]
        # Build conditional means BEFORE shuffling. Each episode starts with
        # independent noise, even when the previous episode ended mid-period.
        idx = torch.arange(len(x))
        old_loc = mu.clone()
        j = idx[corr]-PERIOD
        old_loc[corr,4:] += RHO*(a[j,4:]-mu[j,4:])
        def decision_rms(y):
            return torch.cat((y[:,:2].square().mean(0),
                              y[d,2:].square().mean(0))).sqrt().tolist()
        stats = dict(train_reward=float(r.mean()),train_falls=int((r==-40).sum()),
                     adv_mean=adv.mean().item(),adv_std=adv.std(unbiased=False).item(),
                     adv_p05_p50_p95=adv.quantile(torch.tensor([.05,.5,.95])).tolist(),
                     action_rms=decision_rms(mu),exploration_rms=decision_rms(a-mu))
        adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        logs = []
        for _ in range(PASSES):
            for i in torch.randperm(len(x)).split(BATCH):
                dist = distribution(self,x,a,i,corr)
                ratio = (log_prob(dist,a[i],d[i])-old[i]).exp()
                actor = -torch.minimum(ratio*adv[i],ratio.clamp(.85,1.15)*adv[i]).mean()
                critic = (self.critic(x[i]).flatten()-target[i]).square().mean()
                opt.zero_grad()
                (actor+critic).backward()
                for module in (self.actor,self.critic):
                    torch.nn.utils.clip_grad_norm_(module.parameters(),.5,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                dist = distribution(self,x,a,idx,corr)
                ratio = (log_prob(dist,a,d)-old).exp()
                k = .5*((old_loc-dist.loc)/dist.scale).square()
                kl = (k[:,:2].sum(1)+d*k[:,2:].sum(1)).mean().item()
                error = self.critic(x).flatten()-target
                ev = 1-error.var(unbiased=False)/target.var(unbiased=False).clamp_min(1e-9)
                logs.append(dict(kl=kl,clip_fraction=float(((ratio-1).abs()>.15).float().mean()),
                                 actor_loss=float(-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()),
                                 critic_mse=float(error.square().mean()),explained_variance=ev.item()))
            if kl>TARGET_KL:
                break
        with torch.no_grad():
            change = self(x)-mu
            stats['policy_delta_rms'] = decision_rms(change)
        self.diagnostics = dict(stats,passes=logs)
        return len(x)
