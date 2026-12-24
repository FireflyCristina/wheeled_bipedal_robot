"""Vectorized, low-order flat-ground model. SI units, nose down positive internally."""
import numpy as np

DT = 0.020
INNER_DT = 0.004
RADIUS = 0.0315
TRACK = 0.100  # provisional, measure wheel contact-center spacing
VOLTAGE = 6.5
H_MIN, H_MAX = 0.085, 0.135
ROLL_MAX = np.deg2rad(10)

# Observation names also define the checkpoint's inference contract.
OBS = (
    "pitch_rad", "pitch_rate_rad_s", "roll_rad", "roll_rate_rad_s", "yaw_rate_rad_s",
    "right_rad_s", "left_rad_s", "height_est_m", "roll_target_est_rad", "wheel_odometry_m",
    "drive_target_m_s", "yaw_target_rad_s", "height_target_m", "roll_target_rad",
    "previous_common", "previous_differential", "previous_height", "previous_roll",
)
SCALE = np.array([.2, 2, .2, 2, 2, 10, 10, .035, .15, .3, .35, 1.5, .035, .15,
                  1, 1, 1, 1], dtype=np.float32)
ACTION = ("common_voltage", "differential_voltage", "mean_height", "roll_target")


class WheelLegBatch:
    def __init__(self, size, seed=1, steps=500, randomize=True, task="mixed", auto_reset=True):
        self.size, self.steps, self.randomize, self.task = size, steps, randomize, task
        self.auto_reset = auto_reset
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros((size, 8))
        self.cmd = np.zeros((size, 4))
        self.action = np.zeros((size, 4))
        self.age = np.zeros(size, dtype=int)
        self.odom = np.zeros(size)
        self.height_est = np.zeros(size)
        self.roll_est = np.zeros(size)
        self.mass = np.zeros(size)
        self.com = np.zeros(size)
        self.offset = np.zeros(size)
        self.force_per_v = np.zeros((size, 2))
        self.back_emf = np.zeros((size, 2))
        self.friction = np.zeros(size)
        self.lag = np.zeros(size, dtype=int)
        self.servo_lag = np.zeros(size)
        self.reset(np.arange(size))

    def reset(self, ids):
        n = len(ids)
        if not n:
            return
        def draw(low, high, shape):
            if self.randomize:
                return self.rng.uniform(low, high, shape)
            return (low+high)/2
        self.state[ids] = 0
        self.state[ids, 0] = self.rng.uniform(-.09, .09, n)
        self.state[ids, 1] = self.rng.uniform(-.2, .2, n)
        self.state[ids, 6] = .100
        self.age[ids], self.odom[ids], self.action[ids] = 0, 0, 0
        self.action[ids, 2] = -.4
        self.height_est[ids], self.roll_est[ids] = .100, 0
        self.mass[ids] = draw(.50, 1.05, n)
        self.com[ids] = draw(-.020, .040, n)
        self.offset[ids] = draw(-.040, .040, n)
        self.force_per_v[ids] = draw(.55, .95, (n, 2))
        self.back_emf[ids] = draw(.075, .140, (n, 2))
        self.friction[ids] = draw(.40, .80, n)
        self.servo_lag[ids] = draw(.05, .18, n)
        self.lag[ids] = self.rng.integers(0, 4, n) if self.randomize else 1
        self.commands(ids)

    def commands(self, ids):
        n = len(ids)
        if not n:
            return
        self.odom[ids] = 0
        self.cmd[ids] = np.column_stack((
            self.rng.uniform(-.30,.30,n), self.rng.uniform(-1.4,1.4,n),
            self.rng.uniform(.090,.125,n), self.rng.uniform(-.11,.11,n)))
        if self.task in ("stand","push"):
            self.cmd[ids] = [0,0,.1,0]
        else:
            still = ids[self.rng.random(n)<.30]
            self.cmd[still,:2] = 0

    def wheels(self):
        v, yaw = self.state[:, 2], self.state[:, 3]
        return np.column_stack((v-yaw*TRACK/2, v+yaw*TRACK/2))/RADIUS

    def observe(self):
        pitch, rate, _, yaw, roll, roll_rate, _, _ = self.state.T
        wheel = self.wheels()
        if self.randomize:
            wheel += self.rng.normal(0,.06,wheel.shape)
        obs = np.column_stack((-pitch,-rate,roll,roll_rate,yaw,wheel,self.height_est,
                               self.roll_est,self.odom,self.cmd,self.action))
        if self.randomize:
            obs[:,:5] += self.rng.normal(0,[.002,.016,.002,.016,.014],(self.size,5))
        obs[:,[7,12]] -= .100
        return np.clip(obs/SCALE,-8,8).astype(np.float32)

    def baseline(self, obs):
        """PD pitch plus wheel-speed feedback, differential yaw and leg tracking."""
        x = obs*SCALE
        wheel_speed = x[:,5:7].mean(axis=1)
        target_speed = x[:,10]/RADIUS
        tilt = np.clip(.45*(wheel_speed-target_speed),-4,4)
        raw = .39*(tilt-np.rad2deg(x[:,0]))-.035*np.rad2deg(x[:,1])+.09*target_speed
        assist = .8*np.clip(raw/.85,-1,1)*np.clip(1-abs(wheel_speed)/3,0,1)
        return np.clip(np.column_stack((
            1.5*(raw+assist)/VOLTAGE, .55*(x[:,11]-x[:,4])/VOLTAGE,
            2*((x[:,12]+.100)-H_MIN)/(H_MAX-H_MIN)-1,
            x[:,13]/ROLL_MAX)), -.98, .98).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action),-1,1)
        if a.shape != self.action.shape or not np.all(np.isfinite(a)):
            raise ValueError("expected a finite (batch, 4) action")
        old = self.action
        pitch, rate, vel, yaw, roll, roll_rate, height, actual_roll = self.state.T
        if self.task == "push":
            # Evaluation perturbation only. Opposite signed disturbances
            # for alternating episodes at a height above the wheel axle.
            impulse = (1-2*(np.arange(self.size)%2)) * (
                .12*(self.age==50)-.16*(self.age==200))
            vel += impulse
            rate += 6*impulse
        for tick in range(5):
            u = np.where((tick>=self.lag)[:,None],a,old)
            common = VOLTAGE*u[:,0]
            diff = np.clip(VOLTAGE*u[:,1],-VOLTAGE+abs(common),VOLTAGE-abs(common))
            wheel_v = np.column_stack((common-diff,common+diff))
            force = self.force_per_v*(wheel_v-self.back_emf*self.wheels())
            # Continuous low-speed loss and a per-wheel flat-ground traction bound.
            force -= .28*np.tanh(self.wheels()/.4)
            bound = self.friction*(self.mass+.25)*9.81/2
            force = np.clip(force,-bound[:,None],bound[:,None])
            sum_force = force.sum(axis=1)
            target_h = H_MIN+(H_MAX-H_MIN)*(u[:,2]+1)/2
            room = np.minimum(target_h-H_MIN,H_MAX-target_h)
            target_roll = np.clip(ROLL_MAX*u[:,3],-room/(TRACK/2),room/(TRACK/2))
            height += INNER_DT*np.clip((target_h-height)/self.servo_lag,-.05,.05)
            actual_roll += INNER_DT*np.clip((target_roll-actual_roll)/self.servo_lag,-.6,.6)
            self.height_est += INNER_DT*np.clip((target_h-self.height_est)/.10,-.05,.05)
            self.roll_est += INNER_DT*np.clip((target_roll-self.roll_est)/.10,-.6,.6)
            h = height+self.com
            mh = self.mass*h
            total_mass = self.mass+.28
            inertia = self.mass*(h*h+.06**2)
            moment = mh*9.81*np.sin(pitch-self.offset)-RADIUS*sum_force
            determinant = total_mass*inertia-mh**2
            vel += INNER_DT*(inertia*sum_force-mh*moment)/determinant
            rate += INNER_DT*(total_mass*moment-mh*sum_force)/determinant
            yaw += INNER_DT*((force[:,1]-force[:,0])*TRACK/2-.045*yaw)/.020
            roll_rate += INNER_DT*(70*(actual_roll-roll)-11*roll_rate+1.5*vel*yaw)
            pitch += INNER_DT*rate
            roll += INNER_DT*roll_rate
            self.odom += INNER_DT*vel  # ideal common-wheel odometry, no external localization
        self.age += 1
        cv, cy, ch, cr = self.cmd.T
        still = (abs(cv)<.01)&(abs(cy)<.05)
        cost = (7*pitch**2+.04*rate**2+12*(vel-cv)**2+.42*(yaw-cy)**2
                +260*(height-ch)**2+9*(roll-cr)**2+still*1.8*self.odom**2
                +.025*np.square(a[:,:2]).sum(axis=1)+.07*np.square(a-old).sum(axis=1))
        fallen = (abs(pitch)>np.deg2rad(30)) | (abs(roll)>np.deg2rad(22))
        timeout = self.age>=self.steps
        reward = np.exp(-cost).astype(np.float32)-fallen.astype(np.float32)*3
        self.action = a.copy()
        info = {"fallen":fallen.copy(),"timeout":timeout.copy(),"age":self.age.copy(),
                "pitch":pitch.copy(),"roll_error":roll-cr,"height_error":height-ch,
                "speed_error":vel-cv,"yaw_error":yaw-cy,"still":still,"odom":self.odom.copy()}
        # A timeout is a task horizon with zero terminal reward. A new command
        # mid-episode instead preserves all physical states.
        done = fallen | timeout
        if self.auto_reset:
            self.commands(np.flatnonzero((self.age%150==0)&~done))
            self.reset(np.flatnonzero(done))
        else:
            # Preserve the command/noise random stream after a policy falls,
            # so competing policies receive paired scenarios.
            self.commands(np.flatnonzero(self.age%150==0))
            self.state[done] = 0
            self.state[done,6] = .100
        return self.observe(),reward,done,info
