"""V6 5 ms transition reward. SI, X forward, Y right, yaw right,
roll right side down, pitch nose down. Velocities v/side are heading-relative.
"""
from dataclasses import dataclass
from math import atan2, cos, sin, sqrt, radians, isfinite
from typing import NamedTuple

DT = .005
ROLL = radians(12)


class State(NamedTuple):
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    v: float = 0.
    side: float = 0.
    w: float = 0.
    h: float = .100
    vz: float = 0.
    roll: float = 0.
    roll_rate: float = 0.
    pitch: float = 0.
    pitch_rate: float = 0.


@dataclass(frozen=True)
class Memory:
    tick: int = 0
    acc: float = 0.
    alpha: float = 0.
    height_cmd: float = .100
    roll_cmd: float = 0.
    bank: float = 0.
    bank_rate: float = 0.
    nose: float = 0.
    nose_rate: float = 0.
    extra: float = 0.
    extra_rate: float = 0.
    anchor: tuple | None = None
    lift_rate: float = 0.
    manual_rate: float = 0.


def clip(x, limit):
    return max(-limit, min(x, limit))


def profile(value, rate, goal, limit, ramp):
    # Same discrete braking profile as tools/ideal_motion.js.
    e = goal-value
    half = .5*ramp*DT
    wanted = clip(e/DT, min(limit, sqrt(2*ramp*abs(e)+half**2)-half))
    return rate+clip(wanted-rate, ramp*DT)


def tilt(angle, rate, acceleration, gain):
    goal = clip(gain*atan2(acceleration, 9.81), radians(2))
    rate += DT*(256*(goal-angle)-32*rate)
    return angle+DT*rate, rate


def predict(s: State, command, mem=Memory(), *, gain=.30, planar=None):
    """Compute before acting. Return the next motion target and next episode memory."""
    v_cmd, w_cmd, h_cmd, r_cmd = map(float, command)
    if not all(map(isfinite, (*s, v_cmd, w_cmd, h_cmd, r_cmd, gain))) or not 0 <= gain <= 1:
        raise ValueError('expected finite motion and commands, tilt gain in [0,1]')
    if mem.tick % 4:
        h_cmd, r_cmd = mem.height_cmd, mem.roll_cmd
    else:
        r_cmd = clip(r_cmd, ROLL)
        room = .0825*abs(sin(r_cmd))
        h_cmd = max(.085+room, min(.135-room, h_cmd))

    # Clamp commands, never teleport an externally pushed body to the speed limit.
    if planar is None:
        limit = min(.65, sqrt(max(0.,1.1**2-(s.v*s.w)**2)))
        acc = profile(s.v, mem.acc, clip(v_cmd,.5), limit, 4.)
        v = s.v+DT*acc
        turn_limit = min(1.75, 1.1/max(.001,abs(v)))
        alpha = profile(s.w, mem.alpha, clip(w_cmd,turn_limit), 2.8, 16.8)
        w = s.w+DT*alpha
    else:
        v,w=planar(s.v,s.w,v_cmd,w_cmd)
        acc,alpha=(v-s.v)/DT,(w-s.w)/DT
    dyaw = DT*(s.w+w)/2
    mid = s.yaw+dyaw/2
    dist = DT*(s.v+v)/2
    x, y = s.x+dist*cos(mid), s.y+dist*sin(mid)
    # Carry reference rates across steps. Restarting each ramp from a stalled
    # actuator would reward doing nothing. Integrate half the observed rate
    # mismatch over this step, preserving the browser trajectory at zero error.
    vz = profile(s.h,mem.lift_rate,h_cmd,.035,.2)
    h = s.h+DT*(vz+.5*(s.vz-mem.lift_rate))

    bank, bank_rate = tilt(mem.bank,mem.bank_rate,v*w,gain)
    nose, nose_rate = tilt(mem.nose,mem.nose_rate,acc,gain)
    manual = s.roll-mem.extra
    rate = profile(manual,mem.manual_rate,r_cmd,radians(32),2.8)
    manual += DT*(rate+.5*(s.roll_rate-mem.extra_rate-mem.manual_rate))
    extra = bank*max(0.,1-abs(manual)/ROLL)
    extra_rate = (extra-mem.extra)/DT
    # Only the incremental pitch and its rate are prescribed. A constant trim is free.
    target = State(x,y,s.yaw+dyaw,v,0.,w,h,vz,manual+extra,rate+extra_rate,
                   s.pitch+(nose-mem.nose)+.5*DT*(s.pitch_rate-mem.nose_rate),nose_rate)
    anchor = None
    if not (v_cmd or w_cmd):
        anchor = mem.anchor if mem.anchor is not None else (s.x,s.y)
    return target, Memory(mem.tick+1,acc,alpha,h_cmd,r_cmd,bank,bank_rate,nose,nose_rate,
                          extra,extra_rate,anchor,vz,rate)


# One-step tolerances in State order. These are initial scales, not fitted noise estimates.
SCALE = State(.0001,.0001,.001,.001,.04,.004,.0001,.012,.001,.16,.001,.08)


def reward(target: State, actual: State, memory: Memory, *, failed=False, height_metric=None):
    """Score action t with the measured t+1 state. Timeouts are not falls."""
    delta = actual.yaw-target.yaw
    errors = State(*(a-b for a,b in zip(actual,target)))._replace(yaw=atan2(sin(delta),cos(delta)))
    if not all(map(isfinite,errors)):
        raise ValueError('nonfinite transition')
    if height_metric is None:
        squared = sum((e/scale)**2 for e,scale in zip(errors,SCALE))
    else:
        squared = sum((e/scale)**2 for k,e,scale in zip(State._fields,errors,SCALE)
                      if k not in ('h','vz'))
        squared += height_metric(errors.h,errors.vz,actual.h)
    drift = 0.
    if memory.anchor is not None:
        x,y = memory.anchor
        drift = sqrt((actual.x-x)**2+(actual.y-y)**2)
        squared += (drift/.08)**2
    distance = sqrt(squared/len(errors))
    score = -40. if failed else .1+.9/(1+distance**2)
    return score, dict(distance=distance, residual=errors, target=target, drift=drift,
                       bank=memory.extra, nose=memory.nose)
