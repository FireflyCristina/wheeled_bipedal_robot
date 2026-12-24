"""065 policy inputs. Relative course from the IMU and mean wheel travel only."""
from math import cos, sin, remainder, tau
import numpy as np
from env_064 import AnchorTrial
from full_leg_env import HZ
from full_leg_policy import ActorCritic

EXTRA = ('heading_error_rad','cross_track_m','parked')
SCALES = (.30,.10,1.)


class HistoryPolicy(ActorCritic):
    channels = 22+len(EXTRA)


class Course:
    def __init__(self):
        self.heading = self.cross = 0.
        self.previous = None
        self.tick = None

    def sample(self,tick,turn,travel,gyro,pitch,roll):
        # Integrate only between consecutive non-turning samples. The first
        # neutral sample after a turn establishes the new straight-line axis.
        if turn:
            self.heading = self.cross = 0.
            self.previous = None
        elif self.previous is not None and tick!=self.tick:
            rate = -(gyro[2]*cos(roll)+gyro[1]*sin(roll))/max(.65,cos(pitch))
            delta = rate*(tick-self.tick)/HZ
            self.cross += (travel-self.previous)*sin(self.heading+.5*delta)
            self.heading = remainder(self.heading+delta,tau)
        self.tick = tick
        if not turn:
            self.previous = travel
        return self.heading,self.cross


class HistoryTrial(AnchorTrial):
    policy_factory = HistoryPolicy

    def start(self,seed,reflected=False):
        self.course = Course()
        return super().start(seed,reflected)

    def policy_frame(self,obs):
        base = super().policy_frame(obs)
        heading,cross = self.course.sample(self.age,self.command[1],self.odom,
                                          self.hw.gyro,self.pitch_est,self.roll_est)
        extra = (heading,cross,float(self.odom_origin is not None))
        return np.concatenate((base,np.clip(np.asarray(extra)/SCALES,-8.,8.)))
