"""069: instantaneous motion, braking, anchored pose and excess reversals."""
from math import hypot,isfinite,radians
from env_066 import angle,relative
from env_067 import Memory as BaseMemory,predict as base_predict
from multi_reward import quality
from motion_069 import Oscillation,BANDS
from ideal_reward import DT

MIX = (.10,.50,.25,.15)
NOSE_GAIN,NOSE_LIMIT = 1.,radians(12)


class Memory(BaseMemory):
    def __init__(self):
        super().__init__()
        self.osc = Oscillation()
        self.phase = None
        self.trim = 0.
        self.elapsed = self.travel = self.rotation = 0.


def predict(s,cmd,ref,m,phase,trim):
    if m.pending:
        raise RuntimeError('unscored transition')
    if phase.event:
        m.history.clear()
        m.osc = Oscillation()
        m.elapsed = m.travel = m.rotation = 0.
        m.initial_v,m.initial_w = s.v,s.w
        # Nominal kinetic stopping distances, with a small measurement allowance.
        m.allowance = .025+min(.6,abs(s.v))**2/(2*1.8)
        m.yaw_allowance = .045+min(2.,abs(s.w))**2/(2*6.)
        m.deadline = .15+max(min(.6,abs(s.v))/1.8,min(2.,abs(s.w))/6.)
    target,m = base_predict(s,cmd,ref,m,gain=.6,nose_gain=NOSE_GAIN,nose_limit=NOSE_LIMIT,
                            anchors=(phase.position,phase.heading))
    m.trim,m.phase = trim,phase
    weights = list(m.weights)
    active = phase.kind in ('start','reverse','brake','recover')
    if phase.braking:
        weights[:6] = [.12,.16,1.,.7,.8 if phase.heading else .15,1.]
        weights[13] = 1. if phase.position else .05
    if phase.kind=='hold':
        weights[:8] = [1.,1.,.55,.5,1.,.5,.15,.65]
    else:
        weights[6:8] = (.025,.025) if active else (.05,.05)
    m.weights = tuple(weights)
    return target,m


def reward(target,a,m,*,failed=False):
    if not m.pending:
        raise RuntimeError('predict before scoring')
    s = m.history[-1][0]
    b,W,p = m.reference,m.weights,m.phase
    local = (W[2]*((a.v-target.v)/.014)**2+W[5]*((a.w-target.w)/.055)**2)/(W[2]+W[5])
    free,strong = map(radians,BANDS[p.kind])
    offset = a.pitch-m.trim
    # Tilt is a suggestion within the envelope. Cost outside the envelope
    # is applied after mixing, so it cannot disappear in a saturated term.
    risk = (max(0.,abs(offset)-free)/(strong-free))**2
    rate_scale = .35 if p.kind=='hold' else 1.5
    dv,dw = a.v-b.v,a.w-b.w
    if p.kind=='hold' or p.braking:
        # Finishing earlier than the reference is allowed. No target that
        # asks an already-stopped vehicle to accelerate again.
        dv,dw = a.v,a.w
    errors = {2:dv/.10,3:a.side/.07,5:dw/.40,6:(offset-m.nose)/free,
              7:(a.pitch_rate-b.pitch_rate)/rate_scale,8:(a.roll-b.roll)/.10,
              9:(a.roll_rate-b.roll_rate)/.30,10:(a.h-b.h)/.010,
              11:(a.vz-b.vz)/.025,12:(a.h-m.height_goal)/.020}
    motion = sum(W[k]*x*x for k,x in errors.items())/sum(W[k] for k in errors)
    drift = 0. if m.anchor is None else hypot(a.x-m.anchor[0],a.y-m.anchor[1])
    yaw = 0. if m.park_yaw is None else angle(a.yaw-m.park_yaw)
    def pose(n):
        start,prior = m.history[-min(n,len(m.history))]
        x,y,w = relative(start,a)
        tx,ty,tw = relative(prior,b)
        t = min(n,len(m.history))*DT
        return (W[0]*((x-tx)/max(.008,.12*t))**2+
                W[1]*((y-ty)/max(.006,.065*t))**2+
                W[4]*(angle(w-tw)/max(.025,.40*t))**2)/(W[0]+W[1]+W[4])
    if p.braking:
        m.elapsed += DT
        m.travel += hypot(a.x-s.x,a.y-s.y)
        m.rotation += abs(angle(a.yaw-s.yaw))
        excess = max(0.,m.elapsed-m.deadline)
        position = ((m.travel/m.allowance)**2+(m.rotation/m.yaw_allowance)**2)*.25
        position += (excess/.35)**2
        if a.v*m.initial_v<0:
            position += (a.v/.075)**2
        if a.w*m.initial_w<0:
            position += (a.w/.3)**2
        if p.heading:
            position += (yaw/.08)**2
        if p.position:
            position += (drift/.03)**2
    elif p.kind=='hold':
        position = W[13]*(drift/.030)**2+W[4]*(yaw/.08)**2
    else:
        position = .5*(pose(40)+pose(200))
    oscillation = m.osc.update(a)
    continuity = oscillation*(1. if p.kind=='hold' else .5)
    costs = local,motion,position,continuity
    if not all(map(isfinite,(*costs,risk))):
        raise ValueError('nonfinite reward')
    scales = tuple(map(quality,costs))
    score = sum(w*q for w,q in zip(MIX,scales))/(1.+risk)
    m.pending = False
    return (-40. if failed else score),dict(scales=scales,mask=W,drift=drift,ref_v=b.v,ref_w=b.w,
             phase=p.kind,anchor=p.position,yaw_anchor=p.heading,anchor_yaw_error=yaw,
             pitch=a.pitch,roll=a.roll,v=a.v,w=a.w,v0=s.v,w0=s.w,x=a.x,y=a.y,x0=s.x,y0=s.y,
             pitch_from_trim=offset,brake_rad=m.rotation if p.braking else 0.,
             free_deg=BANDS[p.kind][0],pitch_cost=risk,oscillation=oscillation,
             brake_m=m.travel if p.braking else 0.,brake_s=m.elapsed if p.braking else 0.)
