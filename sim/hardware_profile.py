"""Offline measured timing, sensor replay and wheel/leg actuator approximations."""
from collections import deque
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
from wheel_leg import DT, H_MIN, H_MAX, ROLL_MAX


def stick_step(sticks,target,step,coordinated):
    delta = np.clip(target-sticks,-step,step)
    if coordinated and abs(target[0]-1000)<=35 and abs(target[1]-1000)<=35 and abs(sticks[1]-1000)<=35:
        delta[0] = np.clip(target[0]-sticks[0],-2*step,2*step)
    return delta


def remote_command(channels, pace=5., max_yaw=1.2, roll_max=ROLL_MAX, arm=.050):
    """Valid CH1..4 only. CH5 and receiver validity belong to the supervisor."""
    raw = np.asarray(channels,dtype=float)
    if raw.shape!=(4,) or not np.all((120<=raw)&(raw<=1900)):
        raise ValueError("Expected four valid receiver channels")
    delta = raw-1000.
    turn, drive, lift, lean = np.sign(delta)*np.clip((abs(delta)-35.)/765.,0.,1.)
    roll = -lean*roll_max
    room = arm*abs(np.sin(roll))
    height = np.clip(.100+lift*(.035 if lift>=0 else .015),H_MIN+room,H_MAX-room)
    return np.array([-drive*.0315*pace,turn*max_yaw,height,roll])


@lru_cache
def trace_intervals():
    with np.load(Path(__file__).with_name("intervals.npz")) as data:
        return [data[k] for k in data.files if k.startswith("arr_")]


@lru_cache
def ride_intervals():
    with np.load(Path(__file__).with_name("intervals.npz")) as data:
        return data["ride"]


def drive_variation(seed, ticks, dt):
    """Time-correlated drive efficiency per LR wheel. Bounds are training priors."""
    rng = np.random.default_rng(seed)
    t = np.arange(ticks)*dt

    def drift(period, amplitude):
        knots = np.arange(0.,t[-1]+2*period,period)
        return np.interp(t,knots,rng.uniform(-amplitude,amplitude,len(knots)))

    # Shared supply changes and independent torque tracking error. Independent
    # RNG so turning this on does not change the IMU or encoder samples.
    common = drift(rng.uniform(.20,.65),rng.uniform(.02,.06))
    ratio = np.column_stack([1.+common+drift(rng.uniform(.035,.14),rng.uniform(.03,.10))
                             for _ in range(2)])
    # Brief partial loss of drive on one or both wheels, with smooth edges.
    for _ in range(rng.integers(1,5)):
        duration = rng.uniform(.04,.18)
        start = rng.uniform(0.,max(0.,t[-1]-duration))
        pulse = np.sin(np.pi*np.clip((t-start)/duration,0.,1.))**2
        affected = rng.choice([[1,0],[0,1],[1,1]])
        ratio -= rng.uniform(.08,.24)*pulse[:,None]*affected
    return np.clip(ratio,.65,1.16)


def effective_voltage(magnitude, offset):
    """Unsigned bench fit. The offset already includes unresolved no-load losses."""
    half = np.minimum(.5, offset)
    x = magnitude - offset
    return np.where(x >= half, x, np.maximum(x+half,0)**2/(4*half))


def wheel_demand(volts, speed, gain, dead, rpm_per_v, damping, limit, drive_ratio=None):
    """LR torque. Subtract only the speed losses not already in MuJoCo."""
    if isinstance(gain,list):
        gain=np.asarray(gain)
    d = np.where(volts >= 0, dead[:,0], dead[:,1])
    drive = effective_voltage(np.abs(volts), d)
    if drive_ratio is not None:
        drive *= drive_ratio
    drag = np.maximum(0., gain*(30/math.pi)/rpm_per_v - damping)
    return np.clip(gain*np.copysign(drive,volts) - drag*speed, -limit, limit)


class Hardware:
    def __init__(self, env, rng, options):
        self.rng = rng
        self.dt = env.dt
        self.ticks = 0
        self.a = env.actuation
        self.omega = np.zeros(2)
        self.encoder_filter = env.params.get("encoder_filter",False)
        self.encoder = np.zeros(2)
        self.cascade = env.params.get("encoder_variant")=="F"
        self.policy_speed = np.zeros(2)
        self.first = np.zeros(2)
        self.phase = 0.
        self.jitter = None
        self.drive_variation = None
        if "drive_seed" in options and options.get("disturbance_scale",1.)>0:
            self.drive_variation = drive_variation(options["drive_seed"],options["encoder_ticks"],self.dt)
        if options.get("encoder_jitter",False):
            # Independent RNG: don't change IMU trace, motor or force draws.
            rng2 = np.random.default_rng(options["encoder_seed"])
            self.phase = rng2.uniform(-.5,.5,2)
            # Tree 3 allocates a fresh pair of lags per physical tick, including
            # tick zero. Legacy rollouts retain their original timing traces.
            self.jitter = rng2.uniform(0,.45,(options.get("encoder_ticks",1024),2))
            self.prev_lag = np.zeros(2)
            self.prev_q = np.zeros(2)
        self.gyro = np.zeros(3)
        self.filter_imu = options.get("filter_imu",False)
        self.filtered = np.array([0.,0.,0.,0.,0.,9.81])
        self.history = deque(maxlen=1+round(.0029/self.dt))
        traces = trace_intervals()
        self.trace = traces[rng.integers(len(traces))]
        self.index = rng.integers(len(self.trace))
        self.ride_clock = env.hz==200 and env.adaptive is not None and not env.params.get("legacy_timing")
        if self.ride_clock:
            # Keep the same motor and pose draws when comparing timing profiles.
            self.index = int(self.index*len(ride_intervals())/len(self.trace))
            self.trace = ride_intervals()
        self.next_us = self.last_us = 0
        self.samples = 0
        self.bias = rng.normal(0,np.deg2rad(.04),3)
        self.leg_velocity = np.zeros(2)
        self.hot = np.zeros(2)
        self.derate = options.get("derate",False)
        self.volts = np.zeros(2)
        self.gain = np.full(2,self.a["wheel_torque_per_v_nm"])
        self.dead = np.array(self.a["wheel_offsets_lr_v"])
        self.rpm_per_v = np.full(2,self.a["wheel_rpm_per_v"])
        self.tau = self.a["wheel_torque_time_constant_s"]
        if options.get("random_motor",True):
            self.gain *= rng.uniform(.84,1.16)*rng.uniform(.94,1.06,2)
            self.dead += rng.uniform(-.11,.11,(2,2))
            self.rpm_per_v *= rng.uniform(.94,1.06,2)
            self.tau *= rng.uniform(.7,1.4)
        self.damping = env.model.dof_damping[env.axles]
        imu = env.params["imu"]
        self.gyro_sd = np.deg2rad(imu["gyro_sd_dps"])
        self.acc_sd = 9.81*np.array(imu["acc_sd_g"])
        self.acc_bias = 9.81*np.array(imu["acc_bias_g"])
        self.acc_scale = np.array(imu["acc_scale"])
        ax,ay,az = self.acc_bias + self.acc_scale*[0,0,9.81]
        self.pitch_zero = math.atan2(ax,math.hypot(ay,az))
        self.roll_zero = math.atan2(ay,az)
        self.gravity_sq = ax*ax+ay*ay+az*az
        self.kick_at = options.get("kick_at",rng.uniform(.7,2.))
        self.duration = options.get("duration",rng.uniform(.045,.16))
        phi = rng.uniform(-math.pi,math.pi)
        magnitude = rng.uniform(.25,1.6) if rng.random()<.8 else 0.
        self.force = np.asarray(options.get("force",magnitude*np.array([math.cos(phi),math.sin(phi),0.])))
        self.friction = options.get("friction",rng.uniform(.38,1.05))
        env.model.geom_friction[env.wheel_ids,0] = self.friction
        self.pending = deque()
        self.disturbance_scale = options.get("disturbance_scale",1.)
        if "delay_seed" in options:
            self.delay_rng = np.random.default_rng(options["delay_seed"])
        else:
            self.delay_rng = None
        s = self.disturbance_scale
        if s < 1.:
            for attr,key in (("gain","wheel_torque_per_v_nm"),("dead","wheel_offsets_lr_v"),
                             ("rpm_per_v","wheel_rpm_per_v"),("tau","wheel_torque_time_constant_s")):
                nominal = np.asarray(self.a[key])
                setattr(self,attr,nominal+s*(getattr(self,attr)-nominal))
            self.bias *= s
            self.gyro_sd *= s
            self.acc_sd *= s
            period = 5000 if self.ride_clock else 4000
            self.trace = np.rint(period+s*(self.trace-period)).astype(int)
            if self.jitter is not None:
                self.phase *= s
                self.jitter *= s
        self.applied = env.previous.copy()
        self.next_leg = round(DT/self.dt)

    def advance(self, env, action):
        # Read-start to PWM maxima are not a distribution. Use a bounded prior.
        if self.ticks%env.substeps==0:
            delay = (self.delay_rng or self.rng).uniform(.001,.004182)
            if self.disturbance_scale < 1.:
                delay = .003+self.disturbance_scale*(delay-.003)
            self.pending.append((env.data.time+delay,action.copy()))
        if self.pending and self.pending[0][0]<=env.data.time+1e-10:
            _,self.applied = self.pending.popleft()
        active = self.kick_at<=env.data.time<self.kick_at+self.duration
        env.data.xfrc_applied[env.chassis,:3] = self.force if active else 0.
        self.ticks += 1
        return self.applied

    def demand(self, volts, speed):
        cap = self.a["uq_max_v"]
        if self.derate:
            # Historical runs used independent low-speed derating per wheel.
            high = (abs(speed)<2.) & (abs(volts)>3.)
            self.hot = np.clip(self.hot+self.dt*np.where(high,1.,-.25),0,.7)
            cap = 6.5-3.5*np.clip((self.hot-.5)/.2,0,1)
        self.volts = np.clip(volts,-cap,cap)
        ratio = None if self.drive_variation is None else self.drive_variation[self.ticks]
        return wheel_demand(self.volts,speed,self.gain,self.dead,self.rpm_per_v,
                            self.damping,self.a["wheel_torque_limit_nm"],ratio)

    def leg_step(self, env, goal):
        # src/v8_legs.h LegAxis, m per 20 ms frame.
        if self.ticks<self.next_leg:
            return
        self.next_leg = self.ticks+round(DT/self.dt)
        delta = goal-env.leg_height
        accel = .200*DT**2
        n = np.maximum(1.,np.ceil((np.sqrt(1+8*abs(delta)/accel)-1)/2))
        wanted = np.sign(delta)*np.minimum(.050*DT,abs(delta)/n+(n-1)*accel/2)
        self.leg_velocity += np.clip(wanted-self.leg_velocity,-accel,accel)
        env.leg_height = np.clip(env.leg_height+self.leg_velocity,H_MIN,H_MAX)

    def sample(self, env, gyro, acceleration):
        if self.encoder_filter:
            # The free joint adds one extra qpos coordinate ahead of the axles.
            quantum = 2*math.pi/4096
            q = env.data.qpos[env.axle_positions]
            dt = self.dt
            if self.jitter is not None:
                lag = self.jitter[self.ticks%len(self.jitter)]
                dt = self.dt*(1+self.prev_lag-lag)
                observed = q+lag*(self.prev_q-q)
                self.prev_q,self.prev_lag = q,lag
                q = observed
            angle = np.rint(q/quantum+self.phase)*quantum
            delta = angle-self.encoder
            self.omega += (delta-dt*self.omega)/(.005+dt)
            if self.cascade:
                self.first += (delta-dt*self.first)/(.0025+dt)
                self.policy_speed += dt*(self.first-self.policy_speed)/(.0025+dt)
            else:
                self.policy_speed = self.omega
            env.odom += .0315*float((angle-self.encoder).mean())
            self.encoder = angle
        if self.filter_imu:
            # Approximate 98/94 Hz response with one low-pass stage plus one
            # physics tick of transport lag (~2.7 ms low-frequency delay).
            self.filtered[:3] += self.dt/(self.dt+1/(2*math.pi*98))*(gyro-self.filtered[:3])
            self.filtered[3:] += self.dt/(self.dt+1/(2*math.pi*94))*(acceleration-self.filtered[3:])
            self.history.append((self.filtered[:3].copy(),self.filtered[3:].copy()))
        else:
            self.history.append((gyro.copy(),acceleration.copy()))
        now = round(self.ticks*self.dt*1e6)
        if len(self.history)<self.history.maxlen:
            return None
        if self.ride_clock:
            # The policy is triggered by a fresh IMU frame. Replaying microsecond
            # jitter as whole physics ticks would skip or duplicate frames.
            if self.ticks%env.substeps:
                return None
            dt=self.trace[self.index]*1e-6
        elif now<self.next_us:
            return None
        else:
            dt = (now-self.last_us)*1e-6
        self.last_us = now
        self.next_us = max(self.next_us,now if not self.samples else 0)+self.trace[self.index]
        self.index = (self.index+1)%len(self.trace)
        self.samples += 1
        gyro,acceleration = self.history[-2 if self.filter_imu else 0]
        self.gyro = gyro+self.bias+self.rng.normal(0,self.gyro_sd)
        if not self.encoder_filter:
            self.omega = env.data.qvel[env.axles].copy()
        raw = acceleration*self.acc_scale+self.acc_bias+self.rng.normal(0,self.acc_sd)
        return self.gyro,raw,dt
