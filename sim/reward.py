"""Reward shared by detailed-model experiments. Physical angles use radians."""
import math
from travel_config import settings


def tracking(error, scale):
    return math.exp(-(error/scale)**2)


def heading_cost(angle, cross, rate, standing):
    # World-frame errors only enter the reward. Keep gradients for large misses.
    def penalty(x,scale):
        return abs(x)/(scale+abs(x))
    return (1.15*penalty(angle,math.radians(3)) + .65*penalty(cross,.025)
            + .55*penalty(rate,math.radians(2 if standing else 4)))


def travel_speed_loss(error):
    """Huber error in units of 0.10 m/s. Unit slope outside the transition."""
    x = abs(error)/.10
    return .5*x*x if x <= 1 else x-.5


def motion_reward(*, speed_error, yaw_error, height_error, roll_error,
                  pitch, pitch_rate, lateral_speed, standing, drift,
                  wheel_slip, effort, mechanical_power, action_change, failed,
                  version="v1",hz=50,travel_balance=None,equilibrium=None):
    if version=="v2":
        # Positive, bounded per-step reward. Poor tracking cannot be hidden by
        # collecting all posture points. Keep some credit for successful recovery.
        speed = 1/(1+(speed_error/(.04 if standing else .065))**2)
        if equilibrium is not None and not standing:
            speed = 1/(1+travel_speed_loss(speed_error))
        turn = 1/(1+(yaw_error/(.18 if standing else .28))**2)
        gate = .25+.75*math.sqrt(speed*turn)
        terms = dict(forward=1.65*speed,turn=.85*turn,
                     height=.65*gate*tracking(height_error,.012),
                     roll=.55*gate*tracking(roll_error,.075),alive=.20)
        credit = sum(terms.values())
        costs = dict(
            pitch=.55*(max(0.,abs(pitch)-math.radians(5))/math.radians(15))**2,
            pitch_rate=.10*(pitch_rate/2.)**2,
            lateral=.20*(lateral_speed/.25)**2,
            drift=1.3*(drift/.10)**2 if standing else 0.,
            slip=.28*(wheel_slip/.30)**2,
            effort=.12*effort,power=.05*mechanical_power/5.,
            smooth=.18*action_change)
        if travel_balance is not None:
            idle, ramp = travel_balance
            # A bounded level preference near rest and an independent margin
            # before the 30 degree fall boundary, including during braking.
            level = (pitch/math.radians(4))**2
            if equilibrium is not None:
                level = ((pitch-equilibrium)/math.radians(3))**2 + .1*level
            danger = max(0., abs(pitch)-math.radians(18))/math.radians(12)
            costs["pitch"] = .65*idle*level/(1+level) + 2.*danger**2
            costs["pitch_rate"] = (.10 + .10*idle - .04*ramp)*(pitch_rate/2.)**2
        # Normalize the deductions together to avoid negative survival incentives.
        scale = credit/(3.9+sum(costs.values()))
        terms.update({k:-scale*v for k,v in costs.items()})
        terms["fall"] = -3.9*.25*hz if failed else 0.
        return sum(terms.values()),terms
    if version!="v1":
        raise ValueError("Unknown reward version")
    terms = {
        "forward": 1.6*tracking(speed_error,.15),
        "turn": .8*tracking(yaw_error,.6),
        "height": .8*tracking(height_error,.015),
        "roll": .7*tracking(roll_error,.10),
        # Small lean is useful for acceleration. Penalize large excursions and rate.
        "pitch": -.55*(max(0.,abs(pitch)-math.radians(5))/math.radians(15))**2,
        "pitch_rate": -.10*(pitch_rate/2.)**2,
        "lateral": -.20*(lateral_speed/.25)**2,
        "drift": -.65*min((drift/.20)**2,9.) if standing else 0.,
        "slip": -.28*min((wheel_slip/.30)**2,9.),
        "effort": -.12*effort,
        "power": -.05*min(mechanical_power/5.,10.),
        "smooth": -.18*action_change,
        "fall": -12. if failed else 0.,
    }
    return sum(terms.values()),terms


def tracking_reward(speed,yaw,height,lean,arm,legs,rate,roll,actual_speed):
    """Physical task score. Do not prescribe motor commands or network outputs."""
    def close(error,scale):
        return scale/(scale+abs(error))
    delta = arm*math.sin(lean)
    left,right = legs
    individual = .5*(close(left-height-delta,.005)+close(right-height+delta,.005))
    center = close((left+right)*.5-height,.004)
    tilt = close(roll-lean,.06)
    # Only the score asks for quicker pivots. The policy sees the third-round input.
    pivot = speed==0 and yaw!=0
    goal = yaw*(1+.375*abs(yaw)/1.2) if pivot else yaw
    turn = close(rate-goal,.30 if pivot else .18)
    speed_score = close(actual_speed-speed,.065)
    return (1.05*individual+.60*center+.55*tilt+
            (1.25 if pivot else .80)*turn+(.45 if pivot else .90)*speed_score)


def leg_return(obs, sample, arm):
    """Immediate reward for feasible travel, in mm, before servo clipping."""
    height = 110 + 25*sample[...,0].tanh()
    offset = arm*(math.radians(12)*sample[...,1].tanh()).sin()
    desired = arm*(.15*obs[...,13]).sin()
    error = (height-100-35*obs[...,12]).abs()
    room = 25-(height-110).abs()
    shortage = (desired.abs()-room).clamp_min(0)
    clipped = (offset.abs()-room).clamp_min(0)
    return -(error+.9*shortage+.4*clipped+1.2*(offset-desired).abs())/10


def mirror_bonus(metrics,done,uniform_yaw=False):
    """Match physical responses until either member of a pair resets."""
    import torch
    a,b = metrics[::2],metrics[1::2]
    drive,yaw,h,lean,rate,roll,center = a.unbind(-1)
    mirror = ((a[...,:4]-b[...,:4]*a.new_tensor([1,-1,1,-1])).abs()<1e-5).all(-1)
    live = ~(done[::2]|done[1::2]).cumsum(1).bool()
    turning = yaw.abs()>.1
    goal = yaw if uniform_yaw else yaw*torch.where(drive==0,1+.375*yaw.abs()/1.2,1.)
    # Two equally slow pivots should not earn full credit.
    cost = (rate+b[...,4]).abs()/.45 + ((rate-goal).abs()+(b[...,4]+goal).abs())/.9
    legs = (center-b[...,6]).abs()/.012+(roll+b[...,5]).abs()/.13
    bonus = settings.turn_bonus*turning/(1+cost)+settings.lean_bonus*(lean.abs()>.02)/(1+legs)
    return (bonus*mirror*live).repeat_interleave(2,dim=0)


class TurnWindow:
    """Integrated heading deficit over the first second after a signed turn onset."""
    def __init__(self):
        self.sign = self.age = self.error = 0

    def update(self,goal,rate,hz):
        sign = (1 if goal>0 else -1) if goal else 0
        if not sign or sign!=self.sign:
            self.age = self.error = 0
        self.sign = sign
        if not sign or self.age>=hz:
            return 0.
        self.age += 1
        self.error += (goal-rate)/hz
        return abs(self.error)


def performance_reward(*,speed_error,yaw_error,height_error,roll_error,pitch,pitch_rate,
                       lateral_speed,standing,drift,wheel_slip,effort,mechanical_power,
                       action_change,failed,hz,turning,deficit,support):
    """Continuous physical reward. Equal under reflection of all signed quantities."""
    if failed:
        return -3.9*.40*hz,dict(fall=-3.9*.40*hz)
    def track(x,tol):
        return 1/(1+(x/tol)**2)
    speed = track(speed_error,.042 if standing else .085)
    turn = track(yaw_error,.24 if turning else .12)
    terms = dict(speed=1.15*speed,turn=1.05*turn,
                 simultaneous=.85*speed*turn,
                 balance=.40*track(pitch_rate,.75),
                 height=.45*track(height_error,.009),roll=.5*track(roll_error,.055))
    cost = (.36*max(0,abs(pitch)-.09)**2/.15**2+.16*pitch_rate**2+
            .18*(lateral_speed/.2)**2+.35*(wheel_slip/.3)**2+
            .08*effort+.012*mechanical_power+.12*action_change+.9*(support<2))
    if standing:
        cost += 1.4*(drift/.07)**2
    if turning:
        cost += 1.3*deficit/(.12+deficit)
    scale = 3.9/(4.4+cost)
    terms = {k:v*scale for k,v in terms.items()}
    return sum(terms.values()),terms
