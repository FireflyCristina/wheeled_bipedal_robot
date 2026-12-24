"""V5 rolling locomotion reward. Training only, SI units, 200 Hz."""
import math
from collections import deque
from motion_reference import MotionReference


def track(x, scale):
    return math.exp(-(x / scale)**2)


def cost(x, scale):
    # Quadratic around zero, linear tails. No zero-gradient saturation.
    z = abs(x / scale)
    return z*z if z <= 1 else 2*z-1


def pair_cost(pair, scale):
    return .5*(cost(pair[0], scale)+cost(pair[1], scale))


class RollingReward:
    def __init__(self, hz, arm, enhanced=False):
        self.enhanced = enhanced
        self.window = deque(maxlen=9)
        if hz != 200:
            raise ValueError("Recalibrate finite differences before changing policy rate")
        self.ref = MotionReference(hz, arm)
        self.line = self.park = None
        self.last = self.delta = None
        self.last_speed = self.speed_delta = None
        self.last_legs = None
        self.tick = 0

    def smooth(self, volts, speeds, legs):
        # One requested LR pair per policy tick after assistance and clipping.
        # Ignore undefined differences at reset. Servo requests change at 50 Hz.
        terms = dict(rate=0., curvature=0., wheel_ripple=0., servo_rate=0.)
        if self.last is not None:
            du = tuple(x-y for x,y in zip(volts,self.last))
            dw = tuple(x-y for x,y in zip(speeds,self.last_speed))
            terms['rate'] = -.04*pair_cost(du,1.)
            if self.delta is not None:
                terms['curvature'] = -.02*pair_cost(tuple(x-y for x,y in zip(du,self.delta)),1.)
                # Nominal no-noise baseline: 0.007-0.009 rad/s RMS second difference.
                # Log tails keep fast recoveries cheaper than persistent oscillations.
                ripple = tuple(x-y for x,y in zip(dw,self.speed_delta))
                terms['wheel_ripple'] = -.06*sum(math.log1p((x/.010)**2) for x in ripple)
            self.delta, self.speed_delta = du,dw
        if self.enhanced:
            terms['rate'] *= 2
            terms['curvature'] *= 3
            terms['wheel_ripple'] *= 5/3
            self.window.append(tuple(speeds))
            # Centered residual at t-4: a constant velocity ramp costs zero.
            terms['band'] = 0.
            if len(self.window)==self.window.maxlen:
                diff = [self.window[4][i]-sum(x[i] for x in self.window)/9 for i in (0,1)]
                terms['band'] = -.04*sum(math.log1p((v/.04)**2) for v in diff)
        self.last,self.last_speed = tuple(volts),tuple(speeds)
        if self.tick%4 == 0:
            if self.last_legs is not None:
                terms['servo_rate'] = -.04*pair_cost(tuple(x-y for x,y in zip(legs,self.last_legs)),.005)
            self.last_legs = tuple(legs)
        self.tick += 1
        return terms

    def score(self,cmd,xy,heading,speed,rate,roll,pitch,pitch_rate,roll_rate,
              lateral,slip,wheels,volts,speeds,legs,requested,failed):
        target = self.ref.advance(cmd)
        if failed:
            return -585.,dict(fall=-585.),target
        v,w,h,r = target
        left,right = legs
        straight = w == cmd[1] == 0.
        idle = straight and v == cmd[0] == 0.
        err = cross = drift = 0.
        if not straight:
            self.line = None
        else:
            if self.line is None:
                self.line = (*xy,heading)
            x,y,a = self.line
            err = math.remainder(heading-a,2*math.pi)
            cross = (xy[1]-y)*math.cos(a)-(xy[0]-x)*math.sin(a)
        if not idle:
            self.park = None
        else:
            if self.park is None:
                self.park = tuple(xy)
            drift = math.dist(xy,self.park)
        dv,dw = speed-v,rate-w
        # Preserve a gradient for large errors, including motion in the wrong direction.
        terms = dict(
            alive=.80,
            speed=.95*track(dv,.04 if idle else .10),
            yaw=.75*track(dw,.15 if straight else .35),
            height=.35*track((left+right)*.5-h,.009),
            roll=.30*track(roll-r,.065),
            legs=.175*(track(left-self.ref.left,.009)+track(right-self.ref.right,.009)),
            balance=.40*track(max(0.,abs(pitch)-.07),.12),
            miss=-.10*cost(dv,.20)-.08*cost(dw,.70),
            heading=-.15*(1-track(err,.10)),
            cross=-.10*(1-track(cross,.04)) if not idle else 0.,
            drift=-.30*(1-track(drift,.020)),
            support=-.25*(2-wheels),
            slip=-.08*cost(slip,.25),
            lateral=-.08*cost(lateral,.12),
            rocking=-.08*cost(pitch_rate,1.)-.04*cost(roll_rate,1.5),
            effort=-.04*pair_cost(volts,6.5))
        terms.update(self.smooth(volts,speeds,requested))
        return sum(terms.values()),terms,target
