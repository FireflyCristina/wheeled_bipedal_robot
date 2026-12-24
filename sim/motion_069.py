"""Causal braking and independent parking anchors. No simulator-only inputs."""
from collections import deque
from dataclasses import dataclass
from math import radians
from env_066 import angle
from ideal_reward import DT

BANDS = dict(hold=(5,10),travel=(10,16),turn=(10,16),arc=(12,18),
             start=(18,23),brake=(18,23),reverse=(20,25),recover=(22,26))
SETTLE = dict(speed=.03,yaw=.10,pitch_rate=.20,ticks=20)
IMPACT = dict(speed=.15,dv=.09,yaw=.65,dw=.40,confirm=3,arm=60)


@dataclass(frozen=True)
class Phase:
    kind: str
    position: bool
    heading: bool
    event: bool
    yaw_error: float
    speed: float

    @property
    def braking(self):
        return self.kind in ('brake','recover')


class Control:
    def __init__(self):
        self.travel = deque(maxlen=5)
        self.rates = deque(maxlen=11)
        self.quiet = self.v_count = self.w_count = 0
        self.armed = False
        self.yaw_error = 0.
        self.last = None
        self.phase = None
        self.transition = 'start'
        self.until = 0
        self.tick = None

    def update(self,tick,cmd,ref,odom,dp,w):
        if self.tick==tick:
            return self.phase
        if self.tick is not None and tick!=self.tick+1:
            raise ValueError('nonconsecutive observer ticks')
        self.tick = tick
        self.travel.append(odom)
        v = (odom-self.travel[0])/(max(1,len(self.travel)-1)*DT)
        self.rates.append((v,w))
        u = tuple(cmd[:2])
        change = u!=self.last
        moving = bool(u[0] or u[1])
        before = self.phase
        if moving:
            if change:
                old = self.last or (0.,0.)
                self.transition = 'reverse' if any(a*b<0 for a,b in zip(old,u)) else 'start'
                self.until = tick+(120 if self.transition=='reverse' else 100)
            if tick<self.until or tuple(ref[:2])!=u:
                kind = self.transition
            else:
                kind = 'arc' if all(u) else ('turn' if u[1] else 'travel')
            self.quiet = self.v_count = self.w_count = 0
            self.armed = pos = heading = False
        else:
            pos = heading = before is None
            if before is not None:
                pos,heading = before.position,before.heading
            kind = 'hold' if pos and heading else ('recover' if before.kind=='recover' else 'brake')
            p = SETTLE
            quiet = (len(self.travel)==5 and abs(v)<p['speed'] and
                     abs(w)<p['yaw'] and abs(dp)<p['pitch_rate'])
            self.quiet = self.quiet+1 if quiet else 0
            if kind=='hold' and self.quiet>=IMPACT['arm']:
                self.armed = True
            # Only a sudden, sustained departure from an established hold
            # can release an anchor. Slow creep never refreshes its origin.
            if self.armed:
                q = IMPACT
                v0,w0 = self.rates[0]
                self.v_count = self.v_count+1 if abs(v)>q['speed'] and abs(v-v0)>q['dv'] else 0
                self.w_count = self.w_count+1 if abs(w)>q['yaw'] and abs(w-w0)>q['dw'] else 0
                if self.v_count>=q['confirm']:
                    pos = False
                if self.w_count>=q['confirm']:
                    heading = False
                if not (pos and heading):
                    kind = 'recover'
            if kind!='hold' and self.quiet>=p['ticks']:
                pos = heading = True
                self.armed = False
                self.v_count = self.w_count = self.quiet = 0
                kind = 'hold'
        if heading and before is not None and before.heading:
            self.yaw_error = angle(self.yaw_error+w*DT)
        else:
            self.yaw_error = 0.
        event = change or before is None or (kind=='recover' and before.kind!='recover')
        self.last = u
        self.phase = Phase(kind,pos,heading,event,self.yaw_error,v)
        return self.phase


class Oscillation:
    """Excess variation beyond the shortest path visiting both extrema."""
    def __init__(self):
        self.path = deque(maxlen=31)
        self.tick = 0
        self.cost = 0.

    def update(self,s):
        if self.tick%4==0:
            self.path.append((s.pitch,s.roll,s.v,s.w,s.h))
            self.cost = 0.
            if len(self.path)>2:
                for series,scale in zip(zip(*self.path),(radians(5),radians(5),.14,.55,.015)):
                    tv = sum(abs(x-y) for x,y in zip(series,series[1:]))
                    minimum = 2*(max(series)-min(series))-abs(series[-1]-series[0])
                    self.cost += (max(0.,tv-minimum)/scale)**2
        self.tick += 1
        return self.cost
