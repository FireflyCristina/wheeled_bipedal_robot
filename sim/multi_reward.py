"""062. Causal, constant-work reward for one 200 Hz episode."""
from collections import deque
from math import isfinite
from ideal_reward import DT, State
import soft_reward as soft

DEFAULT = (.5,.1,.4)


class Window:
    def __init__(self,seconds,width):
        self.rows = deque(maxlen=round(seconds/DT))
        self.total = [0.]*width

    def push(self,*values):
        outgoing = self.rows[0] if len(self.rows)==self.rows.maxlen else None
        self.rows.append(values)
        for i,x in enumerate(values):
            self.total[i] += x-(outgoing[i] if outgoing else 0.)
        return tuple(x/len(self.rows) for x in self.total)


class Memory:
    """Private to one episode. Consume predict/reward once per transition in order."""
    def __init__(self):
        self.local = soft.Memory()
        self.reference = None
        self.ref_memory = soft.Memory()
        self.medium = Window(.2,1)
        self.long = Window(1.,4)
        self.pending = False


def predict(s,command,memory,*,gain=.30):
    if memory.pending:
        raise RuntimeError('previous transition not scored')
    planar=getattr(memory,'planar',None)
    target,memory.local = soft.predict(s,command,memory.local,gain=gain,planar=planar)
    # Keep ramp progress even when the robot stalls. World position is never
    # compared to an integrated command path. Parking uses the real release point.
    prior = memory.reference
    if prior is None:
        prior = State(v=s.v,w=s.w,roll=s.roll,pitch=s.pitch)
    memory.reference,memory.ref_memory = soft.predict(prior,command,memory.ref_memory,gain=gain,planar=planar)
    memory.pending = True
    return target,memory


def quality(d2):
    return .1+.9/(1+max(0.,d2))


def reward(target,actual,memory,*,failed=False,weights=DEFAULT):
    if not memory.pending:
        raise RuntimeError('predict before scoring')
    if len(weights)!=3 or not all(isfinite(w) and w>=0 for w in weights) or abs(sum(weights)-1)>1e-8:
        raise ValueError('expected three nonnegative weights summing to one')
    short,info = soft.reward(target,actual,memory.local,failed=failed)
    ref = memory.reference
    dv,dw = actual.v-ref.v,actual.w-ref.w
    # 200 ms RMS response, including inertial angular rates and soft height.
    mid2 = ((dv/.10)**2+(dw/.40)**2+(actual.side/.06)**2+
            ((actual.pitch_rate-ref.pitch_rate)/.25)**2+
            ((actual.roll_rate-ref.roll_rate)/.30)**2+
            ((actual.roll-ref.roll)/.10)**2+info['height_cost'])/7
    avg, = memory.medium.push(mid2)
    # 1 s mean velocity deficits equal missed travel/turn per second in the
    # heading frame. Keep an RMS term so opposite errors cannot cancel.
    mh,_,ma = memory.local.mask
    h2 = mh*((actual.h-target.h)/.005)**2+ma*((actual.h-memory.local.nominal)/.010)**2
    posture = h2+((actual.roll-ref.roll)/.08)**2+(info['drift']/.030)**2
    v,w,energy,hold = memory.long.push(dv,dw,(dv/.06)**2+(dw/.24)**2,posture)
    long2 = ((v/.04)**2+(w/.16)**2+energy+hold)/5
    scales = (short,quality(avg),quality(long2))
    memory.pending = False
    score = -40. if failed else sum(a*b for a,b in zip(scales,weights))
    info.update(scales=scales,mean_error_1s=(v,w),ref_v=ref.v,ref_w=ref.w)
    return score,info
