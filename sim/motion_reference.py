"""Training-only reference and v4 physical tracking score. SI units, clockwise yaw."""
from collections import deque
import math


def toward(value, goal, dt, accel, brake):
    # Stop first. Never jump through zero on reversal.
    if goal*value < 0:
        goal = 0.
    step = dt*(brake if abs(goal)<abs(value) else accel)
    return value+min(step,max(-step,goal-value))


class TravelReference:
    """Reward-only longitudinal target for the travel policy."""
    def __init__(self, hz):
        self.dt = 1/hz
        self.v = 0.
        self.park = None

    def advance(self, cmd, speed, xy):
        drive, yaw = cmd[:2]
        previous = self.v
        self.v = toward(previous, drive, self.dt, .8, .95)
        # Plan the stopping point independently of actual speed. Coasting
        # indefinitely must not allow the policy to escape drift penalties.
        parked = drive == self.v == yaw == 0.
        if not parked:
            self.park = None
        elif self.park is None:
            self.park = tuple(xy)
        drift = math.dist(xy, self.park) if parked else 0.
        idle = math.exp(-(max(abs(drive), abs(self.v))/.08)**2 - (speed/.10)**2)
        idle *= .4 + .6*math.exp(-(yaw/.25)**2)
        ramp = min(1., abs(self.v-previous)/(.8*self.dt))
        return (self.v, *cmd[1:]), parked, drift, (idle, ramp)


class MotionReference:
    def __init__(self,hz,arm):
        self.dt = 1/hz
        self.arm = arm
        self.v = self.yaw = 0.
        self.left = self.right = .1
        self.left_rate = self.right_rate = 0.

    def leg(self,value,vel,target):
        delta = target-value
        dv = .20*self.dt
        n = max(1,math.ceil((math.sqrt(1+8*abs(delta)/(dv*self.dt))-1)/2))
        limit = min(.05,abs(delta)/(n*self.dt)+(n-1)*dv/2)
        desired = math.copysign(limit,delta)
        vel += max(-dv,min(dv,desired-vel))
        return value+vel*self.dt,vel

    def advance(self,cmd):
        v,yaw,h,lean = cmd
        self.v = toward(self.v,v,self.dt,.8,.95)
        self.yaw = toward(self.yaw,yaw,self.dt,4.,5.)
        spread = self.arm*math.sin(lean)
        self.left,self.left_rate = self.leg(self.left,self.left_rate,h+spread)
        self.right,self.right_rate = self.leg(self.right,self.right_rate,h-spread)
        return (self.v,self.yaw,(self.left+self.right)*.5,
                math.asin((self.left-self.right)/(2*self.arm)))


class Tracking:
    def __init__(self,hz,arm):
        self.ref = MotionReference(hz,arm)
        self.dt = 1/hz
        self.window = deque(maxlen=round(.5*hz))
        self.ds = self.da = 0.
        self.park = None
        self.last_common = 0.

    def score(self,cmd,xy,speed,rate,height,roll,pitch,pitch_rate,lateral,slip,
              wheels,common,failed):
        target = self.ref.advance(cmd)
        v,w,h,r = target
        dv,dw = speed-v,rate-w
        if len(self.window)==self.window.maxlen:
            old_v,old_w = self.window.popleft()
            self.ds -= old_v*self.dt
            self.da -= old_w*self.dt
        self.window.append((dv,dw))
        self.ds += dv*self.dt
        self.da += dw*self.dt
        # Anchor only after the planned stop, independent of measured velocity.
        stop = v==w==cmd[0]==cmd[1]==0.
        if not stop:
            self.park = None
        elif self.park is None:
            self.park = tuple(xy)
        drift = math.dist(xy,self.park) if stop else 0.
        du = common-self.last_common
        self.last_common = common
        if failed:
            return -3.9*.75/self.dt,dict(fall=-3.9*.75/self.dt),target
        def track(error,scale):
            return 1/(1+(error/scale)**2)
        def loss(error,scale):
            # Pseudo-Huber has a non-vanishing slope for large errors.
            return math.hypot(1.,error/scale)-1.
        still = v==cmd[0]==0.
        a = track(dv,.037 if still else .075)
        b = track(dw,.13 if not w else .24)
        reverse = max(0.,-math.copysign(1.,v)*speed) if abs(v)>.075 and v*cmd[0]>0 else 0.
        # A separate balance term cannot be traded for a single tracking peak.
        stability = 1/(1+.35*pitch_rate**2+3*(2-wheels)**2+
                       (max(0.,abs(pitch)-.10)/.12)**2+.5*(slip/.45)**2)
        terms = dict(balance=.80*stability,speed=.70*a,yaw=.55*b,both=.55*a*b,
                     distance=.42*track(self.ds,.018 if still else .035),
                     angle=.32*track(self.da,.080),height=.28*track(height-h,.008),
                     lean=.28*track(roll-r,.050))
        for k in terms:
            if k!="balance":
                terms[k] *= stability
        # Penalize persistent errors even when all the tracking peaks are missed.
        terms["miss"] = -min(.8,.11*loss(dv,.08)+.055*loss(dw,.3)+.20*loss(reverse,.065))
        terms["motion"] = -min(.46,.06*loss(lateral,.08)+.12*loss(du,.65)+.05*loss(common,2.))
        terms["park"] = -min(.75,.15*loss(drift,.035)) if stop else 0.
        return sum(terms.values()),terms,target
