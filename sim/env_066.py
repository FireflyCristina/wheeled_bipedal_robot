"""Command-dependent soft masks for motion errors. No actuator targets."""
from collections import deque
from math import atan2, cos, exp, hypot, isfinite, radians, sin
import multi_reward as multi
from env_064 import predict as anchored
from env_065 import HistoryTrial
from ideal_reward import DT, State

# X,Y (window-start heading frame), v, side, yaw, w, pitch, pitch rate,
# roll, roll rate, relative height, lift rate, nominal height, parking drift.
FIELDS = 'x y v side yaw w pitch pitch_rate roll roll_rate h vz nominal park'.split()
MIX=(.15,.30,.55)
PLANAR = (
    (1,1,.50,.50,1,.50,1,1),
    (.50,.60,1,.80,.55,.85,.20,.30),
    (.60,.60,.90,.80,.50,1,.25,.35),
    (.50,.50,1,.70,.50,1,.15,.25),
)


def mask(v,w,h,r):
    blend=((1-v)*(1-w),v*(1-w),(1-v)*w,v*w)
    planar=tuple(sum(a*b for a,b in zip(blend,col)) for col in zip(*PLANAR))
    park=.10+.90*blend[0]
    return planar+(.15+.85*r,.12+.88*r,.18+.82*h,.12+.88*h,.08+.12*h,park)


def angle(x):
    return atan2(sin(x),cos(x))


class Memory(multi.Memory):
    def __init__(self):
        super().__init__()
        self.activity=(0.,)*4
        self.park_yaw=None
        self.history=deque(maxlen=200)
        self.medium=multi.Window(.2,2)
        self.long=multi.Window(1.,2)


def predict(s,cmd,ref,mem,*,gain=.30):
    prev=mem.reference or State(v=s.v,w=s.w,roll=s.roll,pitch=s.pitch)
    target,mem=anchored(s,cmd,ref,mem,gain=gain)
    if mem.local.motion.anchor is None:
        mem.park_yaw=None
    elif mem.park_yaw is None:
        mem.park_yaw=s.yaw
    # Use only exogenous commands and virtual reference motion for activity.
    # Actual speed, errors, and external pushes cannot switch off a penalty.
    motion=mem.ref_memory.motion
    demands=(max(abs(cmd[0]),abs(ref[0]))/.10,
             max(abs(cmd[1]),abs(ref[1]))/.35,
             max(abs(cmd[2]-.1)/.010,abs(ref[2]-.1)/.010,abs(motion.lift_rate)/.02),
             max(abs(cmd[3]),abs(ref[3]),abs(mem.reference.roll-motion.extra))/radians(4))
    def smooth(a,b):
        b=min(1.,b)
        return b+(a-b)*exp(-DT/(.06 if b>a else .30))
    mem.activity=tuple(map(smooth,mem.activity,demands))
    mem.weights=mask(*mem.activity)
    mem.history.append((s,prev))
    return target,mem


def relative(pre,post):
    dx,dy=post.x-pre.x,post.y-pre.y
    c,s=cos(pre.yaw),sin(pre.yaw)
    return c*dx+s*dy,c*dy-s*dx,angle(post.yaw-pre.yaw)


def reward(target,actual,mem,*,failed=False):
    if not mem.pending:
        raise RuntimeError('predict before scoring')
    a,b=actual,mem.reference
    anchor=mem.local.motion.anchor
    drift=0. if anchor is None else hypot(a.x-anchor[0],a.y-anchor[1])
    W=mem.weights
    def term(k,x,scale):
        return W[k]*(x/scale)**2
    def body(ref,short):
        # Never prescribe an absolute pitch or a wheel/leg configuration.
        return (term(2,a.v-ref.v,.001 if short else .10)
            +term(3,a.side,.04 if short else .06)
            +term(5,a.w-ref.w,.004 if short else .40)
            +term(6,a.pitch-target.pitch,.001)
            +term(7,a.pitch_rate-ref.pitch_rate,.08 if short else .25)
            +term(8,a.roll-ref.roll,.001 if short else .10)
            +term(9,a.roll_rate-ref.roll_rate,.16 if short else .30)
            +term(10,a.h-target.h,.005)+term(11,a.vz-target.vz,.018)
            +term(12,a.h-mem.local.nominal,.010))
    norm=sum(W)-(W[13] if anchor is None else 0.)
    d5=(body(target,True)+term(0,a.x-target.x,.0001)+term(1,a.y-target.y,.0001)
        +term(4,angle(a.yaw-target.yaw),.001)+term(13,drift,.08))/norm
    def window(n,buf):
        pre,prior=mem.history[-min(n,len(mem.history))]
        x,y,yaw=relative(pre,a)
        tx,ty,tw=relative(prior,b)
        t=min(n,len(mem.history))*DT
        # For sustained rate errors, integrate the same tolerances over T.
        # A parked robot must also recover its heading after the window expires.
        pose=term(0,x-tx,max(.006,.10*t))+term(1,y-ty,max(.006,.06*t))
        if mem.park_yaw is None:
            pose+=term(4,angle(yaw-tw),max(.02,.40*t))
        else:
            pose+=term(4,angle(a.yaw-mem.park_yaw),.08)
        err,weight=buf.push(body(b,False)+term(13,drift,.030),norm-W[0]-W[1]-W[4])
        return (err+pose)/(weight+W[0]+W[1]+W[4])
    costs=(d5,window(40,mem.medium),window(200,mem.long))
    if not all(map(isfinite,costs)):
        raise ValueError('nonfinite motion cost')
    scales=tuple(map(multi.quality,costs))
    mem.pending=False
    score=-40. if failed else sum(x*y for x,y in zip(scales,MIX))
    return score,dict(scales=scales,drift=drift,mask=mem.weights,ref_v=b.v,ref_w=b.w)


class MaskTrial(HistoryTrial):
    weights=MIX
    initial_memory=Memory
    reward_only_selection=True

    def predict(self,s,command,memory,*,gain):
        return predict(s,command,self.rows[self.age][1],memory,gain=gain)

    def reward(self,target,actual,memory,*,failed=False):
        return reward(target,actual,memory,failed=failed)
