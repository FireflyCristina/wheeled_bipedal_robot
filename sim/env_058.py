"""058 balance curriculum and physical validation."""
import math
import numpy as np
import mujoco
from full_leg_env import Trial, HOME, HZ, RATES
from mujoco_model import leg_angles, LEGS

# Twenty consecutive seeds cover the exact target mixture.
MIX = (['stand']*4+['pitch']*4+['height']*3+['offset']*2+
       ['brake']*3+['push']*3+['asymmetric'])
PROBES = (0,4,8,11,13,16,19)


def probe_seeds(stage,base):
    if stage == 0:
        return [base+i for i in (0,4,8,13,16,19)]
    if stage == 1:
        return [base+i for i in PROBES]
    return list(range(base,base+(10 if stage==2 else 18)))


class BalanceTrial(Trial):
    def __init__(self,stage):
        self.phase = stage
        super().__init__(max(stage,1))

    def set_offset(self,x):
        # Rotate each knee so its endpoint remains at the common wheel center.
        g = self.geometry
        h = g['home_height_m']
        angles = leg_angles(x,h,g)
        self.x[:] = x
        self.data.ctrl[self.servo_ids] = np.tile(angles-self.zero_angles,2)
        for side in LEGS:
            for j,branch in enumerate(('front','rear')):
                sign = 1 if j==0 else -1
                name = side+'_'+branch
                def rod(q,a):
                    dx = q-sign*(g['hip_spacing_m']/2+g['crank_m']*math.cos(a))
                    return math.atan2(h-g['crank_m']*math.sin(a),dx)
                hip = angles[j]-self.zero_angles[j]
                self.data.joint(name+'_hip').qpos[0] = hip
                self.data.joint(name+'_knee').qpos[0] = rod(x,angles[j])-rod(0,self.zero_angles[j])-sign*hip

    def start(self,seed,reflected=False):
        obs = super().start(seed,reflected)
        if self.phase>=2:
            return obs
        rng = np.random.default_rng(seed)
        self.name = MIX[seed%20]
        if self.phase==0 and self.name=='asymmetric':
            self.name = 'pivot'
        self.data.qvel[4] = 0.
        direction = -1 if reflected else 1
        sign = rng.choice([-1.,1.])
        goal = HOME.copy()
        if self.name=='pitch':
            angle = sign*rng.uniform(.015,.065)
            self.data.qpos[3:7] = [math.cos(angle/2),0,math.sin(angle/2),0]
            self.data.qpos[2] += .1*(math.cos(angle)-1)
            self.data.qvel[4] = rng.uniform(-.35,.35)
            self.pitch_est = -angle
        elif self.name=='height':
            goal[2] = rng.choice([.085,.115,.135])
        elif self.name=='offset':
            self.set_offset(sign*rng.uniform(.001,.004))
        elif self.name=='brake':
            goal[0] = sign*rng.uniform(.06,.15)
        elif self.name=='pivot':
            goal[1] = direction*.55
        elif self.name=='push':
            self.hw.kick_at = rng.uniform(2.,4.)
            self.hw.duration = rng.uniform(.06,.12)
            self.hw.force = np.array([sign*rng.uniform(.35,.85),direction*.25,0.])
        elif self.name=='asymmetric':
            self.hw.gain *= 1+direction*sign*rng.uniform(.02,.06)*np.array([1.,-1.])
        if self.name in ('height','brake','pivot'):
            rows = []
            ref = HOME.copy()
            settled = 0
            for k in range(len(self.rows)):
                segment = 0 if k<HZ else 1 if k<len(self.rows)-3*HZ else 2
                cmd = goal if segment==1 else HOME
                ref += np.clip(cmd-ref,-RATES,RATES)
                settled = settled+1 if np.array_equal(ref,cmd) else 0
                rows.append((cmd.copy(),ref.copy(),settled>100,segment))
            self.rows = rows
        mujoco.mj_forward(self.model,self.data)
        self.hist.clear()
        return self.observe()

