"""Raw commands, independent causal references and three distinct motion costs."""
from collections import deque
from math import atan2, cos, hypot, isfinite, radians, sin
import numpy as np
from env_064 import AnchorTrial, parked
from env_065 import HistoryTrial
from env_066 import angle, relative, mask
from env_066_fast import Parking, RECOVERY, planar, references
from ideal_reward import State, DT, clip, ROLL
from multi_reward import quality
from ppo_067 import Policy, PERIOD, episode
from wheel_leg import SCALE

RECOVERY_067 = dict(RECOVERY,speed_ticks=4)
MIX = (.15,.55,.30)
TILT_LIMIT = radians(5)


def tilt(old,acc,gain,limit=TILT_LIMIT):
    goal = clip(gain*atan2(acc,9.81),limit)
    # A bounded first-order response replaces the old second-order filter.
    return old+(goal-old)*DT/(.045+DT)


def integrate(s,v,w):
    turn = (s.w+w)*DT/2
    length = (s.v+v)*DT/2
    return s._replace(x=s.x+length*cos(s.yaw+turn/2),
                      y=s.y+length*sin(s.yaw+turn/2),yaw=s.yaw+turn,v=v,w=w)


class Memory:
    def __init__(self):
        self.reference = State()
        self.history = deque(maxlen=200)
        self.anchor = None
        self.park_yaw = None
        self.nose = self.bank = self.manual = 0.
        self.height_goal,self.roll_goal = .1,0.
        self.tick = 0
        self.pending = False


def predict(s,cmd,ref,m,*,gain=.6,recovering=False,reanchor=False,
            anchors=None,nose_gain=None,nose_limit=TILT_LIMIT):
    if m.pending:
        raise RuntimeError('unscored transition')
    prior = m.reference
    if not m.tick:
        prior = State(pitch=s.pitch)
    if reanchor:
        m.anchor = None
        m.history.clear()
    if anchors is not None:
        position,heading = anchors
        if not position:
            m.anchor = None
        elif m.anchor is None:
            m.anchor = (s.x,s.y)
            m.history.clear()
        if not heading:
            m.park_yaw = None
        elif m.park_yaw is None:
            m.park_yaw = s.yaw
    elif not parked(cmd,ref):
        m.anchor = m.park_yaw = None
    elif m.anchor is None:
        m.anchor,m.park_yaw = (s.x,s.y),s.yaw
        m.history.clear()
    m.history.append((s,prior))
    v,w = ref[:2]
    b = integrate(prior,v,w)
    if m.tick%PERIOD==0:
        m.height_goal,m.roll_goal = cmd[2:]
    dh = clip(m.height_goal-prior.h,.035*DT)
    dr = clip(m.roll_goal-m.manual,.55*DT)
    m.manual += dr
    bank = tilt(m.bank,v*w,gain)
    roll = m.manual+bank*max(0.,1-abs(m.manual)/ROLL)
    nose = tilt(m.nose,(v-prior.v)/DT,gain if nose_gain is None else nose_gain,nose_limit)
    rate = (nose-m.nose)/DT
    b = b._replace(h=prior.h+dh,vz=dh/DT,roll=roll,roll_rate=(roll-prior.roll)/DT,
                   pitch=prior.pitch+nose-m.nose,pitch_rate=rate)
    # A local 5 ms target permits arbitrary constant body trim. Only the
    # independent command reference controls longer-range progress.
    t = integrate(s,*planar(s.v,s.w,*cmd[:2]))
    t = t._replace(pitch=s.pitch+DT*(s.pitch_rate+rate)/2,pitch_rate=rate,
                   h=b.h,vz=b.vz,roll=b.roll,roll_rate=b.roll_rate)
    m.nose,m.bank,m.reference = nose,bank,b
    # A release is an explicit braking command until the reference stops.
    # Never fade the movement mask according to a previous stick position.
    drive = min(1.,abs(cmd[0])/.10) if cmd[0] else float(v!=0)
    turn = min(1.,abs(cmd[1])/.35) if cmd[1] else float(w!=0)
    lift = min(1.,max(abs(cmd[2]-.1)/.01,abs(b.vz)/.02))
    lean = min(1.,max(abs(cmd[3]),abs(m.manual))/radians(4))
    weights = list(mask(drive,turn,lift,lean))
    active = max(drive,turn)
    weights[6:8] = (1-.90*active,1-.90*active)
    if recovering:
        weights[2:8] = (1.,.8,.5,1.,.10,.10)
        weights[13] = .05
    m.weights = tuple(weights)
    m.tick += 1
    m.pending = True
    return t,m


def reward(target,a,m,*,failed=False):
    if not m.pending:
        raise RuntimeError('predict before scoring')
    b,W = m.reference,m.weights
    def term(k,x,scale):
        return W[k]*(x/scale)**2
    # Local changes are scored once. No history of velocity or attitude errors.
    local = (term(2,a.v-target.v,.010)+term(5,a.w-target.w,.04)
             +term(6,a.pitch-target.pitch,.0015))/(W[2]+W[5]+W[6])
    rate_scale = .25+.35*(1-W[7])/.9
    motion = (term(2,a.v-b.v,.10)+term(3,a.side,.06)+term(5,a.w-b.w,.40)
              +term(7,a.pitch_rate-b.pitch_rate,rate_scale)
              +term(8,a.roll-b.roll,.10)+term(9,a.roll_rate-b.roll_rate,.30)
              +term(10,a.h-b.h,.010)+term(11,a.vz-b.vz,.025)
              +term(12,a.h-m.height_goal,.02))
    motion /= sum(W[k] for k in (2,3,5,7,8,9,10,11,12))
    def pose(n):
        start,prior = m.history[-min(n,len(m.history))]
        x,y,yaw = relative(start,a)
        tx,ty,tw = relative(prior,b)
        duration = min(n,len(m.history))*DT
        err = (term(0,x-tx,max(.006,.10*duration))
               +term(1,y-ty,max(.006,.06*duration)))
        if m.park_yaw is None:
            err += term(4,angle(yaw-tw),max(.02,.40*duration))
        return err
    drift = 0. if m.anchor is None else hypot(a.x-m.anchor[0],a.y-m.anchor[1])
    position = .5*(pose(40)+pose(200))
    norm = W[0]+W[1]+W[4]
    if m.anchor is not None:
        position += term(4,angle(a.yaw-m.park_yaw),.08)+term(13,drift,.03)
        norm += W[13]
    costs = local,motion,position/norm
    if not all(map(isfinite,costs)):
        raise ValueError('nonfinite motion cost')
    scales = tuple(map(quality,costs))
    score = -40. if failed else sum(w*q for w,q in zip(MIX,scales))
    m.pending = False
    return score,dict(scales=scales,mask=W,drift=drift,ref_v=b.v,ref_w=b.w)


class Trial(HistoryTrial):
    policy_factory = Policy
    policy_episode = episode
    reward_only_selection = True
    initial_memory = Memory
    reward = staticmethod(reward)
    tilt_gain = .6
    direct_x = True
    weights = MIX

    def start(self,seed,reflected=False):
        self.parking = Parking(RECOVERY_067)
        self.reset_anchor = False
        self.reanchors = 0
        self.held = None
        obs = super().start(seed,reflected)
        self.rows = list(references(self.rows))
        return obs

    def policy_frame(self,obs):
        raw,ref,_,_ = self.rows[min(self.age,len(self.rows)-1)]
        frame = super().policy_frame(obs)
        frame[10:14] = (raw-np.array([0.,0.,.1,0.]))/SCALE[10:14]
        return np.r_[frame,ref[:2]/SCALE[10:12],(self.age%PERIOD)/(PERIOD-1)]

    def parking_feature(self,raw,ref):
        if self.parking.update(self.age,parked(raw,ref),self.odom,-self.hw.gyro[1],self.hw.gyro[2]):
            self.odom_origin = None
            self.reset_anchor = True
            self.reanchors += 1
        return AnchorTrial.parking_feature(self,raw,ref)

    def predict(self,s,command,memory,*,gain):
        reset,self.reset_anchor = self.reset_anchor,False
        return predict(s,command,self.rows[self.age][1],memory,gain=gain,
                       recovering=self.parking.recovering,reanchor=reset)

    def advance(self,action):
        action = np.asarray(action,float).copy()
        if self.age%PERIOD==0:
            self.held = action[2:].clip(-1,1)
        action[2:] = self.held
        return super().advance(action)
