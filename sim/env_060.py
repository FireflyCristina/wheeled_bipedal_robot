"""Opt-in 058/059 PPO adapter. No changes to the existing environments."""
from math import asin, atan2, cos, sin
from env_058 import BalanceTrial
from full_leg_env import HZ
from ideal_reward import DT, Memory, State, predict, reward


def motion_state(env):
    # Use the free joint at the integration boundary. xmat can lag qpos by 1 ms.
    # MuJoCo uses world +Y left and positive yaw left. Body gyro is local.
    x,y,z,q0,q1,q2,q3 = env.data.qpos[:7]
    dx,dy,dz,p,q,r = env.data.qvel[:6]
    yaw = -atan2(2*(q0*q3+q1*q2),1-2*(q2*q2+q3*q3))
    roll = atan2(2*(q0*q1+q2*q3),1-2*(q1*q1+q2*q2))
    pitch = asin(max(-1.,min(1.,2*(q0*q2-q3*q1))))
    left_rate = (q*sin(roll)+r*cos(roll))/max(1e-6,cos(pitch))
    return State(x,-y,yaw,dx*cos(yaw)-dy*sin(yaw),-dx*sin(yaw)-dy*cos(yaw),
                 -left_rate,z-env.geometry['wheel_radius_m'],dz,roll,p+left_rate*sin(pitch),
                 pitch,q*cos(roll)-r*sin(roll))


class IdealTrial(BalanceTrial):
    tilt_gain = .30
    initial_memory = Memory
    predict = staticmethod(predict)
    reward = staticmethod(reward)

    def start(self,seed,reflected=False):
        if HZ*DT != 1 or abs(self.dt*self.substeps-DT)>1e-10:
            raise ValueError('V6 expects 5 ms transitions')
        self.memory = self.initial_memory()
        return super().start(seed,reflected)

    def advance(self,action):
        # Snapshot the raw command before super().advance prepares the next observation.
        target, memory = self.predict(motion_state(self),self.rows[self.age][0],self.memory,
                                 gain=self.tilt_gain)
        obs,_,done,info = super().advance(action)
        self.memory = memory
        score, info['ideal'] = self.reward(target,motion_state(self),memory,failed=info['fall'])
        return obs,float(score),done,info
