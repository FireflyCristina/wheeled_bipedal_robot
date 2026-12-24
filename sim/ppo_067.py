"""PPO on a 5 ms clock. Only new decisions enter the joint likelihood."""
import numpy as np
import torch
from torch.distributions import Normal
from full_leg_policy import ActorCritic
from full_leg_checkpoint import load

GAMMA = .998
LAMBDA = .996
VALUE_SCALE = .01  # numerical units of the critic only
NOISE = torch.tensor([.055,.045,.06,.055,.18,.15])
PERIOD = 4
COLD_ZERO_FALLS = 8


def zero_streak(records):
    count = 0
    for row in reversed(records):
        if row['falls']:
            break
        count += 1
    return count


def cold_stage(out,state,args,pool,factory=None):
    from train_058 import check_stop, validate, commit, save, write_json
    from cold_balance import train
    rows = state['records']
    last = rows[-1]['update'] if rows else 0
    required = args.cold_zero_falls
    streak = zero_streak(rows)
    transfer_test = getattr(factory,'transfer_test',None)
    passed = transfer_test is None or bool(rows and rows[-1].get('transfer_passed'))
    while last < args.steps and (streak < required or not passed):
        check_stop(out)
        last = min(last+10,args.steps)
        net = train(out,args.seed,last,factory or Policy,boost=False,
                    resume=(out/'cold_latest.pt').exists(),parking_input=True)
        check_stop(out)
        row = dict(update=last,**validate(net.state_dict(),0,pool,600000))
        streak = streak+1 if row['falls']==0 else 0
        row.update(zero_streak=streak,zero_required=required)
        if transfer_test is not None and streak>=required:
            check_stop(out)
            row['transfer_checks'] = transfer_test(net.state_dict(),pool)
            passed = bool(row['transfer_checks']) and not any(q['fall'] for q in row['transfer_checks'])
            row['transfer_passed'] = passed
            print(f"S0 step {last} S4 transfer checks {row['transfer_checks']}",flush=True)
        commit(out,state,row,net.state_dict(),0)
    check_stop(out)
    if streak >= required and passed:
        selected = load(out/'cold_latest.pt')
        assert selected['steps']==last
        step = last
    elif required == 2:  # Original 067 runs allowed best-at-budget fallback.
        selected = state['best']
        step = selected['update']
    else:
        print(f'S0 budget exhausted at {last}, zero_falls={streak}/{required}. S4 not started.',flush=True)
        return False
    write_json(out/'transfer.json',dict(steps=step,zero_streak=streak,zero_required=required,last=last))
    save(out/'cold.pt',dict(stage=0,steps=step,seed=args.seed,model=selected['model']))
    print(f'S0 selected step {step}, zero_falls={streak}/{required}',flush=True)


def gae(rewards,values):
    # Each batch element is a complete finite episode including the terminal
    # transition. Both time constants are defined on the physical 5 ms clock.
    result = np.empty(len(rewards),np.float32)
    future = next_value = 0.
    for i in range(len(rewards)-1,-1,-1):
        delta = VALUE_SCALE*rewards[i]+GAMMA*next_value-values[i]
        future = delta+GAMMA*LAMBDA*future
        result[i] = future
        next_value = values[i]
    return torch.from_numpy(result)


def likelihood(mean,action,decision):
    logp = Normal(mean,NOISE).log_prob(action)
    return logp[...,:2].sum(-1) + decision*logp[...,2:].sum(-1)


@torch.no_grad()
def episode(env,net,seed,mirror,training):
    obs = env.start(seed,mirror)
    samples,trace = [],[]
    while True:
        x = torch.from_numpy(obs)
        mean = net(x[None])[0]
        decision = env.age%PERIOD==0
        n = 6 if decision else 2
        a = mean.clone()
        if training:
            a[:n] = Normal(mean[:n],NOISE[:n]).sample()
        if not decision:
            a[2:] = torch.as_tensor(env.held)
        obs,r,done,info = env.advance(a.numpy())
        if training:
            samples.append((x,a,likelihood(mean,a,decision),net.critic(x[None]).item(),r,decision))
        trace.append(info)
        if done:
            return samples,trace


class Policy(ActorCritic):
    channels = 28
    agile_cold = True
    cold_stage = staticmethod(cold_stage)

    @staticmethod
    def advantages(samples):
        x,a,logp,v,r,decision = zip(*samples)
        adv = gae(r,v)
        return (torch.stack(x),torch.stack(a),torch.stack(logp),adv,
                torch.tensor(v)+adv,torch.tensor(decision))

    def ppo_update(self,opt,batch):
        x,a,old,adv,target,decision = [torch.cat(col) for col in zip(*batch)]
        adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        for _ in range(3):
            for i in torch.randperm(len(x)).split(256):
                ratio = (likelihood(self(x[i]),a[i],decision[i])-old[i]).exp()
                actor = -torch.minimum(ratio*adv[i],ratio.clamp(.85,1.15)*adv[i]).mean()
                critic = (self.critic(x[i]).flatten()-target[i]).square().mean()
                opt.zero_grad()
                (actor+critic).backward()
                for module in (self.actor,self.critic):
                    torch.nn.utils.clip_grad_norm_(module.parameters(),.5,error_if_nonfinite=True)
                opt.step()
        return len(x)
