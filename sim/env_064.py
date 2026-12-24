"""064: keep independent drive and encoder displacement inputs, share parking timing."""
from dataclasses import replace
import multi_reward as multi
from env_062 import MultiTrial
from wheel_leg import SCALE


def parked(command,ref):
    # A reversal can pass through zero for one sample without any stop request.
    return not (command[0] or command[1] or ref[0] or ref[1])


def predict(s,command,ref,memory,*,gain=.30):
    """ref is the rate-limited command in rows[t], also available to the actor."""
    previous = memory.local.motion.anchor
    target,memory = multi.predict(s,command,memory,gain=gain)
    anchor = None
    if parked(command,ref):
        anchor = previous if previous is not None else (s.x,s.y)
    motion = replace(memory.local.motion,anchor=anchor)
    memory.local = replace(memory.local,motion=motion)
    return target,memory


class AnchorTrial(MultiTrial):
    parking_input = True

    def start(self,seed,reflected=False):
        self.odom_origin = None
        return super().start(seed,reflected)

    def parking_feature(self,raw,ref):
        if not parked(raw,ref):
            self.park = self.odom_origin = None
            return 0.
        if self.odom_origin is None:
            # Before the first action with a zero reference. Only the
            # encoder displacement is observable; world XY is for evaluation.
            self.odom_origin = self.odom
            self.park = self.data.qpos[:2].copy()
        return (self.odom-self.odom_origin)/SCALE[9]

    def predict(self,s,command,memory,*,gain):
        return predict(s,command,self.rows[self.age][1],memory,gain=gain)

    def advance(self,action):
        origin = self.odom_origin
        error = None if origin is None else self.odom-origin
        obs,score,done,info = super().advance(action)
        info['motion_reward'] = score
        info['parking_error_m'] = error
        if abs(info['drift']-info['ideal']['drift'])>1e-9:
            raise RuntimeError('evaluation and reward parking anchors disagree')
        return obs,score,done,info
