"""058. Run the curriculum in order, or resume a completed checkpoint."""
import argparse
import copy
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import cold_balance
import train_full_leg as ppo
from env_058 import BalanceTrial, probe_seeds
from full_leg_checkpoint import load, save as atomic_save
from full_leg_policy import ActorCritic
import selection_064

# Stability, parking, tracking, symmetry, transitions, recovery.
WEIGHTS = ((.40,.20,.20,.05,.15,0),(.45,.35,0,.10,.10,0),
           (.35,.20,.25,.10,.10,0),(.30,.15,.30,.10,.15,0),(.30,.10,.20,.10,.10,.20))


def retry_busy(fn,*args):
    # Windows readers can briefly hold a destination without FILE_SHARE_DELETE.
    for i in range(9):
        try:
            return fn(*args)
        except PermissionError:
            if i==8:
                raise
            time.sleep(.05*(i+1))


def save(path,state):
    retry_busy(atomic_save,path,state)


def assess(rows,stage):
    old = ppo.rank(rows,stage)
    costs = []
    for r in rows:
        stability = ppo.rank([r],stage)[5]
        parking = max(r['drift']/.08,r['heading']/.18)
        track = max(max(np.array(r['tracking'])/[.12,.45,.012,.10]),
                    max(max(abs(np.array(h['mean_error']))/[.10,.40,.012,.10]) for h in r['holds']))
        costs.append([stability,parking,track,max(r['gap_mm'])/4,r['transition'],(r['recovery_s'] or 0)/1.5])
    components = .6*np.mean(costs,axis=0)+.4*np.max(costs,axis=0)
    if not np.isfinite(components).all():
        raise ValueError('invalid physical metrics')
    result = dict(falls=int(old[0]),qualified=old[:5]==(0,1.,1.,1.,1.),
                score=float(components@WEIGHTS[stage]),stability=float(old[5]),
                tracking=float(old[6]),components=components.tolist())
    if 'balanced_reward' in rows[0]:
        selection_064.combine(result,rows)
    return result


def key(r):
    if r.get('selection')=='return_only':
        return (-r['validation_return'],)
    return r['falls'],not r['qualified'],r['score']


def better(new,old,minimum=0.):
    if 'balanced_reward' in new or new.get('selection')=='return_only':
        return old is None or key(new)<key(old)
    if old is None or key(new)[:2]!=key(old)[:2]:
        return old is None or key(new)[:2]<key(old)[:2]
    return new['stability']<=1.10*old['stability'] and new['score']<old['score']*(1-minimum)


def track(state,row,model,stage):
    best = state.get('best')
    improved = better(row,best)
    if improved:
        state['best'] = dict(row,model=copy.deepcopy(model),stage=stage)
    # For cold training, accumulate small gains until the 1% threshold is met.
    reset = improved and (stage!=0 or 'balanced_reward' in row or better(row,state.get('anchor'),.01))
    if reset:
        state['anchor'] = row.copy()
    state['stale'] = 0 if reset else state.get('stale',0)+1
    for label in ('stability','tracking'):
        if label not in row:
            continue
        old = state.get(label)
        if old is None or (row['falls'],row[label])<(old['falls'],old[label]):
            state[label] = dict(row,model=copy.deepcopy(model),stage=stage)
    entry = dict(row,model=copy.deepcopy(model),stage=stage)
    state['top'] = sorted(state.get('top',[])+[entry],key=key)[:5]
    row.update(improved=improved,stale=state['stale'],best_update=state['best']['update'])


def init(stage,trial=BalanceTrial):
    import signal
    if multiprocessing.current_process().name!='MainProcess':
        signal.signal(signal.SIGINT,signal.SIG_IGN)
    torch.set_num_threads(1)
    ppo.worker_env = trial(stage)
    ppo.worker_net = getattr(trial,'policy_factory',ActorCritic)()


def evaluate_pair(job):
    weights,seed = job
    net,env = ppo.worker_net,ppo.worker_env
    net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    pair = [ppo.episode(net,env,seed,m,False)[1] for m in (False,True)]
    n = min(map(len,pair))
    legs = np.array([[i['legs'] for i in trace[:n]] for trace in pair])
    gap = 1000*np.sqrt(np.mean((legs[0]-legs[1,:,::-1])**2,axis=(0,1)))
    results = []
    for m,trace in enumerate(pair):
        trans = [i for i in trace if not i['steady'] or i['push']] or trace
        # Physical pitch and tracking deviations during changes, including braking.
        loss = [max(abs(i['pitch'])/.14,abs(i['error'][0])/.15,abs(i['error'][1])/.55) for i in trans]
        row = dict(seed=seed,mirror=m,case=env.name,gap_mm=gap.tolist(),
                   transition=float(np.percentile(loss,95)),**ppo.metrics(trace))
        if getattr(env,'reward_only_selection',False):
            from selection_066 import describe
            row.update(describe(trace,len(env.rows)))
        elif 'motion_reward' in trace[0]:
            row.update(selection_064.measure(trace,len(env.rows)))
        results.append(row)
    return results


def validate(model,stage,pool,base):
    weights = {k:v.numpy() for k,v in model.items()}
    jobs = [(weights,s) for s in probe_seeds(stage,base)]
    pairs = map(evaluate_pair,jobs) if pool is None else pool.map(evaluate_pair,jobs)
    rows = [r for pair in pairs for r in pair]
    if rows and 'validation_return' in rows[0]:
        import selection_066
        return dict(selection_066.assess(rows),rows=rows)
    return dict(assess(rows,stage),rows=rows)


def write_json(path,obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    retry_busy(tmp.replace,path)


def publish(out,state,previous=None):
    if not state['records']:
        return
    for label,name in (('best','best'),('stability','best_stability'),('tracking','best_tracking')):
        if label not in state:
            continue
        if previous is None or previous.get(label)!=state[label]['update']:
            save(out/(name+'.pt'),state[label])
    top = out/'topk'
    top.mkdir(exist_ok=True)
    for i,item in enumerate(state['top'],1):
        if previous is None or previous.get(i)!=item['update']:
            save(top/f'{i}.pt',item)
    tmp = out/'training.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(r)+'\n' for r in state['records']),encoding='utf8')
    retry_busy(tmp.replace,out/'training.jsonl')


def commit(out,state,row,model,stage):
    previous = {k:state[k]['update'] for k in ('best','stability','tracking') if k in state}
    previous.update({i:r['update'] for i,r in enumerate(state.get('top',[]),1)})
    track(state,row,model,stage)
    state['records'].append(row)
    save(out/'latest.pt',state)
    publish(out,state,previous)
    if row.get('selection')=='return_only':
        limit=row.get('patience',10)
        suffix=f"/{limit}" if limit else " (no early stop)"
        progress = (f"zero_falls={row['zero_streak']}/{row.get('zero_required',2)}" if 'zero_streak' in row else
                    f"stale={row['stale']}{suffix}")
        print(f"S{stage} update={row['update']} validation_return={row['validation_return']:.6f} "
              f"best={row['best_update']} {progress} falls={row['falls']}",flush=True)
        return
    extra = f" reward={row['balanced_reward']:.4f}" if 'balanced_reward' in row else ''
    patience = 8 if stage==0 and not extra else 10
    print(f"S{stage} update={row['update']} score={row['score']:.4f} falls={row['falls']} "
          f"stable={row['stability']:.3f} tracking={row['tracking']:.3f} "
          f"qualified={row['qualified']} best={row['best_update']} stale={row['stale']}/{patience}{extra}",flush=True)


def check_stop(out):
    if (out/'STOP').exists() or (out.parent/'STOP').exists():
        raise KeyboardInterrupt


def cold(out,state,args,pool,parking_input=False,policy_factory=ActorCritic):
    if hasattr(policy_factory,'cold_stage'):
        return policy_factory.cold_stage(out,state,args,pool)
    last = state['records'][-1]['update'] if state['records'] else 0
    while last<args.steps:
        if (state['stale']>=selection_064.PATIENCE if parking_input else last>=500 and state['stale']>=8):
            break
        check_stop(out)
        interval = selection_064.COLD_INTERVAL if parking_input else (50 if last else 100)
        target = min(args.steps,last+interval)
        net = cold_balance.train(out,args.seed,target,policy_factory,boost=False,
                                 resume=(out/'cold_latest.pt').exists(),parking_input=parking_input)
        check_stop(out)
        print(f'S0 transfer test at step {target}',flush=True)
        row = dict(update=target,**validate(net.state_dict(),0,pool,600000))
        commit(out,state,row,net.state_dict(),0)
        last = target
    if last<args.steps:
        print(f'S0 early stop at {last}',flush=True)
    # Different seeds for choosing between the retained candidates.
    finalists = []
    for item in state['top']:
        check_stop(out)
        row = dict(update=item['update'],**validate(item['model'],0,pool,750000))
        finalists.append(row)
    selected = min(finalists,key=key)
    model = next(t['model'] for t in state['top'] if t['update']==selected['update'])
    write_json(out/'finalists.json',finalists)
    save(out/'cold.pt',dict(stage=0,steps=selected['update'],seed=args.seed,model=model))
    print(f"S0 selected step {selected['update']} from {len(finalists)} candidates",flush=True)


def train(out,state,args,pool,stage,source,policy_factory=ActorCritic,advance_best=False,
          direct_s4=False,patience=10):
    net = policy_factory()
    opt = torch.optim.Adam([dict(params=net.actor.parameters(),lr=getattr(net,'actor_lr',3e-5)),
                            dict(params=net.critic.parameters(),lr=getattr(net,'critic_lr',1e-3))])
    if state['records']:
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
    else:
        ck = load(source)
        if direct_s4:
            if stage!=4 or ck['stage']!=0 or source.name!='cold.pt' or ck['seed']!=args.seed:
                raise ValueError('direct S4 requires selected S0 checkpoint')
            print(f"S4 initialized from S0 step {ck['steps']} ({source})",flush=True)
        elif ck['stage']!=stage-1 or (stage>1 and not advance_best and not ck['qualified']):
            raise ValueError('invalid stage input')
        elif advance_best and stage>1:
            if source.name!='best.pt':
                raise ValueError('expected the previous stage best.pt')
            print(f"S{stage} initialized from S{stage-1} best E{ck['update']} ({source})",flush=True)
        net.load_state_dict(ck['model'])
        state.update(next_seed=args.seed+1,total_steps=0)
    for k in range(len(state['records']),args.updates+1):
        if patience and state['stale']>=patience:
            break
        check_stop(out)
        print(f'S{stage} epoch {k}/{args.updates}',flush=True)
        seed = state['next_seed']
        steps = 0
        if k:
            env = None if pool else ppo.worker_env
            batch,state['next_seed'] = ppo.collect_batch(net,env,seed,args.steps_per_epoch,2,pool)
            steps = ppo.update(net,opt,batch)
            if hasattr(net,'diagnostics'):
                print('PPO '+json.dumps(net.diagnostics,allow_nan=False),flush=True)
            del batch
            state['total_steps'] += steps
        result = validate(net.state_dict(),stage,pool,600000)
        if k and hasattr(net,'diagnostics'):
            result['ppo'] = net.diagnostics
        if direct_s4:
            result['patience']=patience
            result['reward_version']=args.reward_version
        row = dict(update=k,steps=steps,total_steps=state['total_steps'],first_seed=seed if k else None,
                   pairs=state['next_seed']-seed,**result)
        state.update(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        commit(out,state,row,state['model'],stage)
    if patience and state['stale']>=patience:
        print(f'S{stage} early stop after {patience} epochs without improvement',flush=True)
    check_stop(out)
    if state['best'].get('selection')=='return_only':
        held=validate(state['best']['model'],stage,pool,900000)
        write_json(out/'heldout.json',dict(update=state['best']['update'],**held))
        return True
    if not state['best']['qualified']:
        return False
    held = validate(state['best']['model'],stage,pool,900000)
    write_json(out/'heldout.json',dict(update=state['best']['update'],**held))
    if not held['qualified']:
        return False
    save(out/'qualified.pt',state['best'])
    return True


def retain_best(out,stage):
    # Completion and qualification are separate. Never promote a failed
    # physical evaluation to qualified.pt.
    source = out/'best.pt'
    best = load(source)
    if best['stage']!=stage:
        raise ValueError(f'wrong stage in {source}')
    marker = out/'completed.json'
    if marker.exists():
        saved = json.loads(marker.read_text(encoding='utf8'))
        if (saved['stage'],saved['best_update'])!=(stage,best['update']):
            raise ValueError(f'best changed after completion in {out}')
    else:
        checked=best.get('selection')!='return_only'
        write_json(marker,dict(stage=stage,best_update=best['update'],source=source.name,
                               fixed_qualified=bool(best['qualified']) if checked else None,
                               qualified=(out/'qualified.pt').exists() if checked else None))
    print(f"S{stage} retained best E{best['update']} at {source}",flush=True)
    return source


def run(args,trial=BalanceTrial,experiment=None,initial=None,advance_best=False):
    from contextlib import nullcontext
    root = args.root
    path = root/'recipe.json'
    recipe = dict(seed=args.seed,steps=args.steps,updates=args.updates,steps_per_epoch=args.steps_per_epoch,
                  patience=10,interval=1,weights=[list(w) for w in WEIGHTS],robot=ppo.load_parameters(),
                  noise=ppo.NOISE.tolist(),torch=str(torch.__version__),version='058')
    if experiment is not None:
        recipe.update(experiment)
    if args.resume:
        if json.loads(path.read_text(encoding='utf8'))!=recipe:
            raise ValueError('resume requires original training recipe')
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(path,recipe)
    if initial is not None and not (root/'s0/cold.pt').exists():
        (root/'s0').mkdir(exist_ok=True)
        save(root/'s0/cold.pt',initial)
    direct_s4=recipe.get('stages')==[0,4]
    if direct_s4:
        args.reward_version=recipe['reward']
    for stage in ([0,4] if direct_s4 else range(5)):
        out = root/f's{stage}'
        out.mkdir(exist_ok=True)
        check_stop(out)
        result = out/('qualified.pt' if stage else 'cold.pt')
        if advance_best and stage and (result.exists() or (out/'completed.json').exists()):
            source = retain_best(out,stage)
            continue
        if result.exists():
            source = result
            continue
        latest = out/'latest.pt'
        state = load(latest) if latest.exists() else dict(records=[],stale=0)
        publish(out,state)
        torch.manual_seed(args.seed+stage)
        print(f"S{stage} workers={args.workers} evaluations={len(state['records'])} stale={state['stale']}",flush=True)
        if args.workers==1:
            init(stage,trial)
            manager = nullcontext(None)
        else:
            manager = ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn'),
                                          initializer=init,initargs=(stage,trial))
        with manager as pool:
            if stage==0:
                if cold(out,state,args,pool,parking_input=getattr(trial,'parking_input',False),
                        policy_factory=getattr(trial,'policy_factory',ActorCritic)) is False:
                    return 2
            elif not train(out,state,args,pool,stage,source,getattr(trial,'policy_factory',ActorCritic),
                           advance_best,direct_s4,recipe['patience']):
                if not advance_best:
                    print(f'S{stage} did not qualify. See {out}. No advancement.',flush=True)
                    return 2
                print(f'S{stage} did not qualify. Retaining best under automatic progression.',flush=True)
        source = retain_best(out,stage) if advance_best and stage else result
    print(f'Finished S4: {source}',flush=True)
    return 0


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('sim/runs/058_formal'))
    parser.add_argument('--seed',type=int,default=57001)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--updates',type=int,default=80)
    parser.add_argument('--steps-per-epoch',type=int,default=50000)
    parser.add_argument('--workers',type=int,default=min(6,os.cpu_count() or 1))
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if min(args.steps,args.updates,args.workers,args.steps_per_epoch)<1 or not 0<=args.seed<599999:
        parser.error('invalid budget, worker count or seed')
    try:
        raise SystemExit(run(args))
    except KeyboardInterrupt:
        print('Paused. Clear STOP if present and rerun with --resume.',flush=True)
        raise SystemExit(130)

