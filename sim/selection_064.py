"""Deterministic validation for the anchor policy. No effect on PPO returns."""
import numpy as np

COLD_INTERVAL = 10
PATIENCE = 10
REWARD_SHARE = .60


def measure(trace,planned_steps):
    # A fall is ranked separately. Never amortise the -40 terminal penalty
    # over a tiny prefix, or prefer a short prefix of an unsuccessful run.
    rewards = np.array([0. if i['fall'] else i['motion_reward'] for i in trace])
    active = np.array([bool(i['push'] or np.any(np.asarray(i['raw']) != (0.,0.,.1,0.))) for i in trace])
    moving = float(rewards[active].mean()) if active.any() else None
    neutral = float(rewards[~active].mean()) if not active.all() else None
    parts = [x for x in (moving,neutral) if x is not None]
    transient = np.array([not i['steady'] or i['push'] for i in trace])
    change = rewards[transient] if transient.any() else rewards
    return dict(active_reward=moving,neutral_reward=neutral,balanced_reward=sum(parts)/len(parts)*len(trace)/planned_steps,
                scale_rewards=np.mean([i['ideal']['scales'] for i in trace if not i['fall']],axis=0).tolist()
                if any(not i['fall'] for i in trace) else [0.,0.,0.],
                park_peak_m=float(max(i['drift'] for i in trace)),
                transition=float(1.-np.percentile(change,5)))


def combine(result,rows):
    values = np.array([r['balanced_reward'] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError('nonfinite motion reward')
    # Give each case equal representation, including its reflected runs.
    means = [values[[r['case']==case for r in rows]].mean() for case in sorted({r['case'] for r in rows})]
    result['balanced_reward'] = float(np.mean(means))
    result['physical_cost'] = cost = result['score']
    result['score'] = REWARD_SHARE*(1.-result['balanced_reward'])+(1.-REWARD_SHARE)*cost/(1.+cost)
