"""057. Standalone rollout adapter over the existing 1 ms MuJoCo plant."""
from collections import deque
import numpy as np
from mujoco_env import WheelLeg3D, leg_angles, JOINT_LIMITS, load_parameters

HZ = 200
HOME = np.array([0.,0.,.100,0.])
LIMIT = .005


def sequence(stage, seed, reflected=False):
    rng = np.random.default_rng(seed)
    amp = rng.choice([.25,.6,1.])
    # Reserve endpoint coverage for both validation and unseen evaluation.
    endpoint = seed>=600000 and (seed%300000)<(0,1,5,9,9)[stage]
    if endpoint:
        amp = 1.
    v = (0,.18,.35,.50,.50)[stage]*amp*rng.choice([-1,1])
    w = (0,.6,1.2,1.75,1.75)[stage]*(1 if endpoint else rng.choice([.25,.6,1.]))*rng.choice([-1,1])
    h = rng.choice([.085,.100,.115,.135])
    if endpoint:
        h = .085
    r = rng.choice([-1,1])*np.deg2rad(rng.choice([6,12]))
    a,b = [v,0,.10,0],[0,w,.10,0]
    c,d = [v,w,h,r],[-v,-w,.22-h,-r]
    cases = {
        'stand':[HOME], 'drive':[a,[-v,0,.10,0]], 'pivot':[b,[0,-w,.10,0]],
        'height':[[0,0,h,0],[0,0,.22-h,0]],
        'lean':[[0,0,h,r],[0,0,h,-r]],
        'arc':[[v,w,h,0],[v,-w,h,0]],
        'release':[c], 'reverse':[c,d], 'mixed':[a,c,b,d]}
    count = (0,1,5,9,9)[stage]
    name = list(cases)[seed%count]
    current = HOME.copy()
    rows = []
    moves = cases[name]
    if seed < 600000:
        # Keep complete release/stop windows. Split the mixed sequence across runs.
        if name == 'mixed':
            start = int(rng.integers(3))
            moves = moves[start:start+2]
        duration = rng.uniform(5.5,6.5)/len(moves)
        segments = [(1.,HOME)]+[(duration,cmd) for cmd in moves]+[(3.,HOME)]
    else:
        segments = [(1.,HOME)]+[(rng.uniform(3.25,4.5),cmd) for cmd in moves]+[(3.,HOME)]
    for index,(seconds,cmd) in enumerate(segments):
        goal = np.array(cmd,float)
        if reflected:
            goal[[1,3]] *= -1
        margin = .0825*abs(np.sin(goal[3]))
        goal[2] = np.clip(goal[2],.085+margin,.135-margin)
        settled = 0
        for tick in range(round(seconds*HZ)):
            # Stick step and attainable reference are separate, including abrupt release.
            current += np.clip(goal-current,-RATES,RATES)
            room = .0825*abs(np.sin(current[3]))
            current[2] = np.clip(current[2],.085+room,.135-room)
            settled = settled+1 if np.array_equal(current,goal) else 0
            steady = settled > 100
            rows.append((goal.copy(),current.copy(),steady,index))
    return name,rows


RATES = np.array([.65,2.8,.035,.55])/HZ


def score(errors, motion, tracking_weight):
    # Bounded loss leaves a positive survival margin even during recovery.
    stable = np.mean(np.tanh(np.asarray(motion)**2))
    squared = np.square(errors)
    tracking = np.mean(squared/(1+squared))
    return 1.-.62*stable-tracking_weight*tracking, stable, tracking


class Trial(WheelLeg3D):
    parking_input = False  # Older checkpoints were trained with slot 9 masked.

    def __init__(self, stage, lock_x=False):
        params = load_parameters()
        params['encoder_variant'] = 'F'
        if stage < 3:
            dead = np.mean(params['actuation']['wheel_offsets_lr_v'],axis=0)
            params['actuation']['wheel_offsets_lr_v'] = [dead.tolist()]*2
        super().__init__(params,robust=True,hz=HZ)
        self.roll_limit = np.deg2rad(12)
        self.stage = stage
        self.lock_x = lock_x

    def start(self,seed,reflected=False):
        self.name,self.rows = sequence(self.stage,seed,reflected)
        stress = self.stage == 4 and seed%4 != 0
        opts = dict(command=HOME,random_motor=stress,disturbance_scale=(0.,0.,.4,1.,1.)[self.stage],
                    delay_seed=seed,encoder_jitter=stress,encoder_seed=seed,
                    encoder_ticks=len(self.rows)*self.substeps+10)
        if not stress:
            opts.update(force=np.zeros(3),friction=.8)
        super().reset(seed=seed,options=opts)
        # This path does not instantiate Adaptive. Undo the known affine
        # calibration here, otherwise even the ideal plant sees +0.04034 g.
        self.hw.acc_sd = self.hw.acc_sd/self.hw.acc_scale
        self.hw.acc_scale = np.ones(3)
        self.hw.acc_bias = np.zeros(3)
        self.hw.pitch_zero = self.hw.roll_zero = 0.
        self.hw.gravity_sq = 9.81**2
        # Fixed unloaded home calibration, computed once before any action.
        # MuJoCo positive pitch is nose-down, the IMU observation is nose-up.
        self.home_pitch = self.balance_angle()
        if self.stage == 1:
            self.data.qvel[4] = .15 if seed%2 else -.15
        if stress:
            self.hw.kick_at = 2.5
            self.hw.duration = .1
            self.hw.force = np.array([(-1.)**seed,.5*(-1.)**(seed//2),0.])
        if reflected:
            self.hw.force[1] *= -1
        self.x = np.zeros(2)
        self.dx = np.zeros(2)
        self.prev_x = np.zeros(2)
        self.hw.applied = np.r_[self.previous,self.prev_x]
        self.hist = deque(maxlen=8)
        self.slow = None
        self.last = None
        self.park = None
        self.heading = None
        return self.observe()

    def observe(self):
        raw,ref,_,segment = self.rows[min(self.age,len(self.rows)-1)]
        release = not self.parking_input and self.name=='release' and segment==2
        self.command = (raw if release else ref).copy()
        obs = self._observe()
        obs[0] += self.home_pitch/.2
        obs[9] = self.parking_feature(raw,ref) if self.parking_input else 0.
        frame = self.policy_frame(obs)
        self.hist.appendleft(frame)
        while len(self.hist)<8:
            self.hist.append(frame)
        return np.concatenate(self.hist).astype(np.float32)

    def policy_frame(self,obs):
        return np.r_[obs,self.x.mean()/LIMIT,(self.x[0]-self.x[1])/(2*LIMIT),self.prev_x]

    def _servo_target(self,applied):
        if self.hw.ticks % 20 == 0:
            goal = LIMIT*np.clip(applied[4]+np.array([1,-1])*applied[5],-1,1)
            if self.lock_x:
                goal[:] = 0
            if getattr(self,'direct_x',False):
                # Keep the stroke and slew limits. Joint speed and dynamics
                # are enforced separately in WheelLeg3D._advance.
                self.dx = np.clip(goal-self.x,-.0008,.0008)
            else:
                self.dx += np.clip(np.clip((goal-self.x)*.3,-.0008,.0008)-self.dx,-.00008,.00008)
            self.x = np.clip(self.x+self.dx,-LIMIT,LIMIT)
        angles = np.concatenate([leg_angles(x,h,self.geometry) for x,h in zip(self.x,self.leg_height)])
        limits = np.deg2rad(JOINT_LIMITS)
        if np.any(angles<limits[:,0]) or np.any(angles>limits[:,1]):
            raise ValueError('leg outside calibrated joint window')
        return angles-np.tile(self.zero_angles,2)

    def advance(self,action):
        action = np.asarray(action,float)
        if action.shape!=(6,) or not np.isfinite(action).all():
            raise ValueError('expected six finite actions')
        action = action.clip(-1,1)
        raw,ref,steady,segment = self.rows[self.age]
        for _ in range(self.substeps):
            self._advance(action)
        self.previous,self.prev_x = action[:4],action[4:]
        self.age += 1
        p,r,u,h,slip,fall,contacts = self._physical_metrics()
        rot = self.data.xmat[self.chassis].reshape(3,3)
        legs = (self.data.xpos[self.wheel_bodies]-self.data.xpos[self.chassis])@rot
        v = self.data.qvel[:2]@rot[:2,0]/max(.1,np.linalg.norm(rot[:2,0]))
        w = -(u[2]*np.cos(r)+u[1]*np.sin(r))/max(.1,np.cos(p))
        error = np.array([v,w,h,r])-ref
        signal = np.r_[u[1],u[0],error[:2],legs[:,0],legs[:,2]]
        if self.last is None:
            self.last = self.slow = signal
        self.slow = self.slow+(signal-self.slow)/21
        ripple = signal-self.slow
        leg_speed = (signal[4:]-self.last[4:])*HZ
        self.last = signal
        if not self.parking_input:
            if np.any(ref[:2]):
                self.park = None
            elif self.park is None:
                self.park = self.data.qpos[:2].copy()
        drift = 0 if self.park is None else np.linalg.norm(self.data.qpos[:2]-self.park)
        yaw = np.arctan2(rot[1,0],rot[0,0])
        if ref[1] or self.heading is None:
            self.heading = yaw
        heading_error = 0 if ref[1] else (yaw-self.heading+np.pi)%(2*np.pi)-np.pi
        motion = [p/.14,u[1]/.9,u[0]/.9,ripple[0]/.25,ripple[1]/.25,
                  ripple[2]/.045,ripple[3]/.22,np.linalg.norm(leg_speed)/.13,
                  slip/.15,(2-contacts)*2,np.linalg.norm(ripple[4:])/.004]
        reward,stability,tracking = score([*(error/[.10,.4,.012,.10]),drift/.08,heading_error/.15],
                                          motion,[0,.10,.24,.32,.32][self.stage])
        done = fall or self.age==len(self.rows)
        info = dict(fall=bool(fall),steady=bool(steady),segment=segment,raw=raw,ref=ref,
                    push=bool(np.any(self.data.xfrc_applied[self.chassis,:3])),
                    x_target=self.x.copy(),leg_speed=leg_speed,
                    error=error,pitch=p,ripple=ripple,legs=legs[:,[0,2]],drift=drift,heading=heading_error,
                    stability=stability,tracking=tracking,contacts=contacts,slip=slip)
        return self.observe(),float(reward-40*fall),done,info

