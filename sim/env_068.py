"""068: common physical geometry, projected IMU rates and servo estimates."""
import gymnasium as gym
import numpy as np
from env_064 import AnchorTrial, parked
from env_067 import Trial as Base
from observer_068 import Observer, HALF_TRACK
from wheel_leg import SCALE
from ppo_068 import Policy, episode


class Trial(Base):
    policy_factory = Policy
    policy_episode = episode

    def __init__(self,stage=4):
        super().__init__(stage)
        self.leg_arm = self.geometry['wheel_track_m']/2
        if not np.isclose(self.leg_arm,HALF_TRACK):
            raise ValueError('068 leg geometry disagrees with the firmware')
        self.observation_space = gym.spaces.Box(-8.,8.,(8*self.policy_factory.channels,),dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.,1.,(6,),dtype=np.float32)

    def start(self,seed,reflected=False):
        self.observer = Observer()
        return super().start(seed,reflected)

    def reset(self,*,seed=None,options=None):
        if seed is None:
            seed = int(self.np_random.integers(1,600000))
        return self.start(seed,(options or {}).get('reflected',False)),{}

    def step(self,action):
        x,r,done,info = self.advance(action)
        fall = bool(info['fall'])
        return x,r,fall,bool(done and not fall),info

    def fuse_sample(self,gyro,acc,dt):
        speed = self.geometry['wheel_radius_m']*float(self.hw.policy_speed.mean())
        self.observer.imu(gyro,acc,dt,speed)
        self.pitch_est = -self.observer.pitch
        self.roll_est = self.observer.roll
        self.pitch_rate = -self.observer.dp

    def parking_feature(self,raw,ref):
        if self.parking.update(self.age,parked(raw,ref),self.odom,
                               -self.observer.dp,self.observer.yaw_rate):
            self.odom_origin = None
            self.reset_anchor = True
            self.reanchors += 1
        return AnchorTrial.parking_feature(self,raw,ref)

    def policy_frame(self,obs):
        # Stage 0 may initialize a known static tilt during reset.
        if not self.age:
            self.observer.pitch = -self.pitch_est
        frame = super().policy_frame(obs)
        f = self.observer.features(self.home_pitch)
        frame[:5] = f[:5]/SCALE[:5]
        frame[7:9] = f[5:7]/SCALE[7:9]
        frame[18:20] = np.asarray(f[7:9])/.005
        return np.clip(frame,-8.,8.)

    def advance(self,action):
        if np.shape(action)!=(6,) or not np.isfinite(action).all():
            raise ValueError('expected six finite actions')
        self.observer.legs(self.leg_height,self.x)
        return super().advance(action)
