"""Train one stage at a time. Only validated checkpoints unlock the next stage."""
import argparse
import copy
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from full_leg_checkpoint import load,save
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

from full_leg_env import Trial, load_parameters
from full_leg_policy import ActorCritic

NOISE = torch.tensor([.055,.045,.06,.055,.12,.1])
CASES = (0,1,5,9,9)


def episode(net,env,seed,mirror,training):
    if hasattr(env,'policy_episode'):
        return env.policy_episode(net,seed,mirror,training)
    obs = env.start(seed,mirror)
    samples,trace = [],[]
    with torch.no_grad():
        while True:
            x = torch.from_numpy(obs)[None]
            mean = net(x)[0]
            dist = Normal(mean,NOISE)
            a = dist.sample() if training else mean
            obs,reward,done,info = env.advance(a.numpy())
            if training:
                samples.append((x[0],a,dist.log_prob(a).sum(),net.critic(x).item(),reward))
            trace.append(info)
            if done:
                return samples,trace


def advantages(samples):
    x,a,logp,v,r = zip(*samples)
    adv = np.zeros(len(r),np.float32)
    future = next_v = 0.
    for t in reversed(range(len(r))):
        future = r[t]+.995*next_v-v[t]+.995*.97*future
        adv[t],next_v = future,v[t]
    adv = torch.from_numpy(adv)
    return torch.stack(x),torch.stack(a),torch.stack(logp),adv,torch.tensor(v)+adv


def update(net,opt,batch):
    if hasattr(net,'ppo_update'):
        return net.ppo_update(opt,batch)
    x,a,old,adv,target = [torch.cat(col) for col in zip(*batch)]
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
    for _ in range(3):
        for i in torch.randperm(len(x)).split(256):
            ratio = (Normal(net(x[i]),NOISE).log_prob(a[i]).sum(1)-old[i]).exp()
            actor = -torch.minimum(ratio*adv[i],ratio.clamp(.85,1.15)*adv[i]).mean()
            critic = (net.critic(x[i]).flatten()-target[i]).square().mean()
            opt.zero_grad()
            (actor+.01*critic).backward()
            for module in (net.actor,net.critic):
                torch.nn.utils.clip_grad_norm_(module.parameters(),.5,error_if_nonfinite=True)
            opt.step()
    return len(x)


def pitch_bands(rows):
    # Compare equal 1 s windows inside holds. Never splice two maneuvers.
    peaks = np.zeros(3)
    for segment in sorted({i['segment'] for i in rows}):
        p = np.degrees([i['pitch'] for i in rows if i['segment']==segment])
        for end in range(len(p),199,-100):
            power = 2*np.abs(np.fft.rfft(p[end-200:end])/200)**2
            peaks = np.maximum(peaks,np.sqrt([power[a:b+1].sum() for a,b in ((1,4),(5,14),(15,40))]))
    return peaks.tolist()


def recovery(trace):
    end = max((k for k,i in enumerate(trace) if i['push']),default=-1)
    if end<0:
        return None
    good = 0
    for k,i in enumerate(trace[end+1:]):
        ok = abs(i['pitch'])<.12 and max(abs(i['error'])/[.12,.45,.015,.12])<=1 and i['contacts']==2
        good = good+1 if ok else 0
        if good==60:
            return (k+1)/200
    return len(trace)/200


def metrics(trace):
    # Keep failed trajectories in the denominator, including falls before first hold.
    rows = [i for i in trace if i['steady']] or trace
    def rms(key):
        return np.sqrt(np.mean(np.square([i[key] for i in rows]),axis=0))
    rip = rms('ripple')
    return dict(fall=trace[-1]['fall'],ticks=len(trace),pitch_peak=float(max(abs(i['pitch']) for i in trace)),
                recovery_s=recovery(trace),x_target_rms_mm=(rms('x_target')*1000).tolist(),
                pitch_bands_deg=pitch_bands(rows),rate_rms=rip[:2].tolist(),
                speed_ripple=float(rip[2]),yaw_ripple=float(rip[3]),
                leg_ripple_mm=(rip[4:]*1000).tolist(),tracking=rms('error').tolist(),
                drift=float(rms('drift')),heading=float(rms('heading')),
                holds=[dict(segment=s,ref=group[0]['ref'].tolist(),
                            mean_error=np.mean([i['error'] for i in group],axis=0).tolist())
                       for s in sorted({i['segment'] for i in rows})
                       for group in [[i for i in rows if i['segment']==s]]])


def evaluate(net,env,base,pairs):
    results = []
    for seed in range(base,base+pairs):
        pair = [episode(net,env,seed,m,False)[1] for m in (False,True)]
        n = min(map(len,pair))
        legs = np.array([[i['legs'] for i in trace[:n]] for trace in pair])
        gap = np.sqrt(np.mean((legs[0]-legs[1,:,::-1])**2,axis=(0,1)))
        for m,trace in enumerate(pair):
            results.append(dict(seed=seed,mirror=m,case=env.name,gap_mm=(gap*1000).tolist(),**metrics(trace)))
    return results


def rank(rows,stage):
    # Worst trajectory dominates. Limits are provisional, SI except leg measurements.
    falls = sum(r['fall'] for r in rows)
    stability = max(max(r['pitch_peak']/.35,max(np.array(r['pitch_bands_deg'])/[.8,.25,.12]),
                        max(r['rate_rms'])/.25,r['speed_ripple']/.045,
                        r['yaw_ripple']/.22,max(r['leg_ripple_mm'])/2.) for r in rows)
    track = max(max(max(np.array(r['tracking'])/[.12,.45,.012,.10]),
                    max(max(abs(np.array(h['mean_error']))/[.10,.40,.012,.10]) for h in r['holds']),
                    r['drift']/.08,r['heading']/.18) for r in rows)
    symmetry = max(max(r['gap_mm'])/4 for r in rows)
    recovery_ratio = max((r['recovery_s'] or 0)/1.5 for r in rows) if stage==4 else 0
    return (falls,max(1.,stability),max(1.,track),max(1.,symmetry),max(1.,recovery_ratio),
            stability,track,symmetry,recovery_ratio)


def init_worker(stage,lock_x):
    global worker_env,worker_net
    import signal
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    torch.set_num_threads(1)
    worker_net = ActorCritic()
    worker_env = Trial(stage,lock_x)


def sample_pair(net,env,seed):
    pair = []
    estimate = getattr(net,'advantages',advantages)
    paired = getattr(env,'paired_rewards',None)
    for reflected in (False,True):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2*seed+int(reflected))
            samples,trace = episode(net,env,seed,reflected,True)
        pair.append((samples,trace) if paired else estimate(samples))
    if paired:
        return [advantages(samples) for samples in paired(pair)]
    return pair


def worker_job(job):
    weights,seed,training = job
    worker_net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    if not training:
        return evaluate(worker_net,worker_env,seed,1)
    return [tuple(t.numpy() for t in row) for row in sample_pair(worker_net,worker_env,seed)]


def run_pairs(net,env,pool,seeds,training):
    if pool is None:
        for s in seeds:
            yield sample_pair(net,env,s) if training else evaluate(net,env,s,1)
        return
    weights = {k:v.numpy() for k,v in net.state_dict().items()}
    jobs = [(weights,s,training) for s in seeds]
    for pair in pool.map(worker_job,jobs):
        if training:
            pair = [tuple(torch.from_numpy(t) for t in row) for row in pair]
        yield pair


def collect_batch(net,env,seed,min_steps,min_pairs,pool=None):
    batch = []
    steps = 0
    while steps < min_steps or len(batch) < 2*min_pairs:
        # A full training pair contains at most 4200 ticks. Never dispatch
        # extra pairs merely to fill idle workers at the end of an epoch.
        needed = max(min_pairs-len(batch)//2,(min_steps-steps+4199)//4200)
        end = seed+min(needed,16)
        if end>600000:
            raise ValueError('training seeds must be below validation range')
        for pair in run_pairs(net,env,pool,range(seed,end),True):
            steps += sum(len(row[0]) for row in pair)
            batch.extend(pair)
            seed += 1
            target = f'/{min_steps}' if min_steps else ''
            print(f'  pairs={len(batch)//2} steps={steps}{target}',flush=True)
    return batch,seed


def publish(out,state):
    # latest.pt is authoritative even if stopped during log or best-file export.
    if state['best'] is not None:
        save(out/'best.pt',state['best'])
        if state['best']['qualified']:
            save(out/'qualified.pt',state['best'])
    tmp = out/'training.jsonl.tmp'
    with tmp.open('w',encoding='utf8') as f:
        for record in state['records']:
            print(json.dumps(record),file=f)
    tmp.replace(out/'training.jsonl')


def main(args,pool):
    torch.set_num_threads(1 if pool is None else 2)
    torch.manual_seed(args.seed)
    net = ActorCritic()
    stage = args.stage
    env = Trial(stage,args.lock_x) if pool is None else None
    count = CASES[stage]
    def validation(base,n):
        return [r for pair in run_pairs(net,env,pool,range(base,base+n),False) for r in pair]
    if args.eval:
        net.load_state_dict(load(args.source)['model'])
        rows = validation(900000 if args.heldout else 600000,args.pairs or 2*count)
        print(json.dumps(dict(rank=rank(rows,stage),rows=rows)))
        return
    out = args.out
    if args.lock_x or args.heldout or not out:
        raise ValueError('training needs --out and both x channels')
    recipe = dict(options=vars(args),robot=load_parameters(),noise=NOISE.tolist(),
                  validation=list(range(600000,600000+2*count)),torch=str(torch.__version__))
    config = dict(stage=stage,seed=args.seed,steps=args.steps_per_epoch,pairs=args.pairs or 2,
                  interval=args.interval,robot=recipe['robot'],noise=recipe['noise'],
                  source=str(args.source.resolve()))
    opt = torch.optim.Adam([dict(params=net.actor.parameters(),lr=3e-5),
                            dict(params=net.critic.parameters(),lr=1e-3)])
    latest = out/'latest.pt'
    if args.resume:
        state = load(latest)
        if state['config']!=config or args.updates<state['update']:
            raise ValueError('resume needs matching stage, source, seed, sampling, validation and robot settings')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        publish(out,state)
    else:
        ck = load(args.source)
        if ck['stage'] != stage-1 or (stage>1 and not ck.get('qualified')):
            raise ValueError('start from cold.pt or the preceding qualified stage')
        net.load_state_dict(ck['model'])
        out.mkdir(parents=True,exist_ok=False)
        state = dict(config=config,update=-1,best=None,rank=None,records=[],next_seed=args.seed,
                     total_steps=0,model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        save(latest,state)
    (out/'recipe.json').write_text(json.dumps(recipe,default=str,indent=2),encoding='utf8')
    print(f'S{stage} workers={args.workers} completed={state["update"]} target={args.updates}',flush=True)
    for k in range(state['update']+1,args.updates+1):
        if (out/'STOP').exists():
            raise KeyboardInterrupt
        print(f'S{stage} epoch {k}/{args.updates}',flush=True)
        steps = 0
        first_seed = state['next_seed']
        if k:
            batch,state['next_seed'] = collect_batch(net,env,first_seed,args.steps_per_epoch,args.pairs or 2,pool)
            steps = update(net,opt,batch)
            del batch
            state['total_steps'] += steps
        record = dict(stage=stage,update=k,steps=steps,total_steps=state['total_steps'],
                      pairs=state['next_seed']-first_seed,first_seed=first_seed if k else None)
        if k%args.interval==0 or k==args.updates:
            print(f'  validating {2*count} pairs',flush=True)
            rows = validation(600000,2*count)
            key = tuple(float(x) for x in rank(rows,stage))
            record.update(rank=key,rows=rows)
            if state['rank'] is None or key<state['rank']:
                state['rank'] = key
                state['best'] = dict(model=copy.deepcopy(net.state_dict()),stage=stage,update=k,
                                     qualified=key[:5]==(0,1.,1.,1.,1.),source=str(args.source),seed=args.seed)
        state['records'].append(record)
        state.update(update=k,model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        save(latest,state)
        publish(out,state)
        print(f'  saved epoch={k} total={state["total_steps"]} best={state["rank"][:5]}',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('stage',type=int,choices=range(1,5))
    p.add_argument('--out',type=Path)
    p.add_argument('--seed',type=int,default=57002)
    p.add_argument('--updates',type=int,default=80)
    p.add_argument('--pairs',type=int,help='minimum training pairs or exact evaluation pairs')
    p.add_argument('--steps-per-epoch',type=int,default=50000,
                   help='minimum new environment steps per PPO update (default 50000, 0 for pairs only)')
    p.add_argument('--interval',type=int,default=5)
    p.add_argument('--eval',action='store_true')
    p.add_argument('--heldout',action='store_true')
    p.add_argument('--lock-x',action='store_true')
    p.add_argument('--workers',type=int,default=min(6,os.cpu_count() or 1))
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    if args.steps_per_epoch < 0 or (args.pairs is not None and args.pairs < 1):
        p.error('steps must be nonnegative and pairs must be positive')
    if args.workers<1 or args.interval<1 or args.updates<0 or args.seed<0 or (args.eval and args.resume):
        p.error('invalid worker count, interval, updates, seed or resume mode')
    pool = None
    try:
        if args.workers>1:
            pool = ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn'),
                                       initializer=init_worker,initargs=(args.stage,args.lock_x))
        main(args,pool)
    except KeyboardInterrupt:
        print('Paused. Clear STOP if present and rerun with --resume. Unfinished epoch will replay.',flush=True)
        raise SystemExit(130)
    finally:
        if pool:
            pool.shutdown(wait=True,cancel_futures=True)


