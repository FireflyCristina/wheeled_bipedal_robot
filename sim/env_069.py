"""069 keeps 068 validation cases, changes the training events and stop observer."""
import numpy as np
from env_068 import Trial as Base
from env_066_fast import references
from full_leg_env import HOME,RATES
from ppo_068 import Policy as BasePolicy,episode
from ppo_067 import cold_stage
from motion_069 import Control
from reward_069 import Memory,predict,reward,MIX
from wheel_leg import SCALE

EXTRA = ['anchor_yaw_error_rad','yaw_anchor_valid','braking','recovering']
DISTRIBUTION = ['hold']*3+['brake']*5+['drive']*3+['turn']*3+['pose']*2+['mixed']*4


TRANSFER = [(600004,False),(600000,False),(600000,True)]


def transfer_probe(job):
    import torch
    weights,seed,mirror = job
    # Keep the S0 worker and its random stream intact in serial mode too.
    with torch.random.fork_rng(devices=[]):
        net = Policy().eval()
        net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
        env = Trial(4)
        _,trace = episode(env,net,seed,mirror,False)
    return dict(seed=seed,mirror=mirror,case=env.name,ticks=len(trace),fall=bool(trace[-1]['fall']))


class Policy(BasePolicy):
    channels = 32
    free_pitch = True

    @staticmethod
    def transfer_test(model,pool):
        weights = {k:v.numpy() for k,v in model.items()}
        jobs = [(weights,s,m) for s,m in TRANSFER]
        return list((pool.map if pool is not None else map)(transfer_probe,jobs))

    @staticmethod
    def cold_stage(out,state,args,pool):
        return cold_stage(out,state,args,pool,factory=Policy)


def training_rows(seed,mirror,n):
    rng = np.random.default_rng(seed+6900000)
    # Rotate assignments across blocks so the hardware stress seed (mod 4)
    # and the direction of external kicks are not tied to a single maneuver.
    block,index = divmod(seed,len(DISTRIBUTION))
    kind = DISTRIBUTION[(index*7+block)%len(DISTRIBUTION)]
    v = float(rng.choice([.18,.35,.5]))*rng.choice([-1,1])
    w = float(rng.choice([.55,1.2,1.75]))*rng.choice([-1,1])
    h = rng.choice([.085,.115,.135])
    r = np.deg2rad(rng.choice([-12,-6,6,12]))
    a,b = (v,0,.1,0),(-v,0,.1,0)
    t,u = (0,w,.1,0),(0,-w,.1,0)
    arc = (v,w,.1,0)
    if kind=='pose':
        if block%2:
            r = 0.  # height alone, including both mechanical endpoints
        else:
            h = .11  # roll alone
    pose = (0,0,h,r)
    combo = (-v,-w,h,r)
    segments = dict(hold=[HOME],brake=[a,HOME,b,a,HOME,b],drive=[a,b],
                    turn=[t,HOME,u,arc],pose=[pose,(0,0,.22-h,-r)],
                    mixed=[arc,combo,HOME,t,a,pose])[kind]
    # Preserve the original total length and paired hardware randomization.
    length = n-200-400
    parts = rng.uniform(.85,1.15,len(segments))
    cuts = np.rint(np.cumsum(parts)*length/parts.sum()).astype(int)
    raw_rows = []
    current = HOME.copy()
    for j,(cmd,ticks) in enumerate([(HOME,200),*zip(segments,np.diff(np.r_[0,cuts])),(HOME,400)]):
        raw = np.array(cmd,float)
        if mirror:
            raw[[1,3]] *= -1
        room = .0825*abs(np.sin(raw[3]))
        raw[2] = np.clip(raw[2],.085+room,.135-room)
        for _ in range(ticks):
            current += np.clip(raw-current,-RATES,RATES)
            margin = .0825*abs(np.sin(current[3]))
            current[2] = np.clip(current[2],.085+margin,.135-margin)
            raw_rows.append((raw,current.copy(),False,j))
    kick = float(rng.uniform(1.1,n/200-1.1))
    return kind,list(references(raw_rows)),kick


class Trial(Base):
    policy_factory = Policy
    initial_memory = Memory
    weights = MIX
    reward = staticmethod(reward)

    def start(self,seed,reflected=False):
        self.control = Control()
        x = super().start(seed,reflected)
        if self.phase==4 and seed<600000:
            self.name,self.rows,kick = training_rows(seed,reflected,len(self.rows))
            if seed%4:
                self.hw.kick_at = kick
        return x

    def parking_feature(self,raw,ref):
        p = self.control.update(self.age,raw,ref,self.odom,self.observer.dp,self.observer.yaw_rate)
        if not p.position:
            self.park = self.odom_origin = None
            return 0.
        if self.odom_origin is None:
            self.odom_origin = self.odom
            self.park = self.data.qpos[:2].copy()
        return (self.odom-self.odom_origin)/SCALE[9]

    def policy_frame(self,obs):
        x = super().policy_frame(obs)
        p = self.control.phase
        return np.r_[x,np.clip(p.yaw_error/.30,-8.,8.),float(p.heading),
                     float(p.kind=='brake'),float(p.kind=='recover')]

    def predict(self,s,command,memory,*,gain):
        return predict(s,command,self.rows[self.age][1],memory,self.control.phase,self.home_pitch)

    def advance(self,action):
        x,r,done,info = super().advance(action)
        info['estimate_error'] = (self.home_pitch-float(x[0])*.2-info['ideal']['pitch'],
                                  float(x[2])*.2-info['ideal']['roll'])
        info['drift_valid'] = info['ideal']['anchor']
        return x,r,done,info
