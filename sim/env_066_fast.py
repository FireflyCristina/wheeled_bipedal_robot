"""Direct S4 experiment: ramp-limited commands and disturbance-aware parking."""
from collections import deque
from dataclasses import replace
from math import sqrt
import numpy as np
from env_064 import parked
from env_066 import Memory, MaskTrial, predict
from ideal_reward import DT, clip

LIMITS=dict(acc=1.5,brake=1.8,yaw_acc=5.,yaw_brake=6.,combined=2.,
            max_v=.5,max_w=1.75,jerk=None,yaw_jerk=None)
RECOVERY=dict(trigger=.15,slow=.03,yaw=.10,pitch_rate=.12,settle_ticks=20,
              arm_ticks=60,speed_ticks=10)


def move(value,goal,acc,brake):
    if value*goal<0:
        goal=0.
    limit=brake if abs(goal)<abs(value) else acc
    return goal if abs(goal-value)<=limit*DT else value+clip(goal-value,limit*DT)


def planar(v,w,v_cmd,w_cmd):
    p=LIMITS
    grip=p['combined']
    available=sqrt(max(0.,grip**2-(v*w)**2))
    v=move(v,clip(v_cmd,p['max_v']),min(p['acc'],available),min(p['brake'],available))
    w=move(w,clip(w_cmd,min(p['max_w'],grip/max(.001,abs(v)))),p['yaw_acc'],p['yaw_brake'])
    return v,w


def references(rows):
    v=w=0.
    settled=0
    for raw,old,_,segment in rows:
        v,w=planar(v,w,*raw[:2])
        ref=old.copy()
        ref[:2]=v,w
        settled=settled+1 if np.array_equal(raw,ref) else 0
        yield raw,ref,settled>100,segment


class FastMemory(Memory):
    planar=staticmethod(planar)


class Parking:
    def __init__(self,settings=RECOVERY):
        self.settings=settings
        self.travel=deque(maxlen=settings['speed_ticks']+1)
        self.armed=self.recovering=False
        self.quiet=0
        self.tick=None

    def update(self,tick,idle,odom,pitch_rate,yaw_rate):
        # Only observable signals. A normal braking transient cannot re-anchor
        # until the robot has first demonstrated a stationary hold.
        if not idle:
            self.travel.clear()
            self.armed=self.recovering=False
            self.quiet=0
            self.tick=None
            return False
        if tick==self.tick:
            return False
        self.tick=tick
        self.travel.append(odom)
        if len(self.travel)<self.travel.maxlen:
            return False
        p=self.settings
        speed=abs(odom-self.travel[0])/(DT*p['speed_ticks'])
        if self.armed and speed>p['trigger']:
            self.armed=False
            self.recovering=True
        quiet=speed<p['slow'] and abs(pitch_rate)<p['pitch_rate'] and abs(yaw_rate)<p['yaw']
        self.quiet=self.quiet+1 if quiet else 0
        if self.recovering and self.quiet>=p['settle_ticks']:
            self.recovering=False
            self.quiet=0
            return True
        if self.quiet>=p['arm_ticks']:
            self.armed=True
        return False


class FastTrial(MaskTrial):
    initial_memory=FastMemory

    def start(self,seed,reflected=False):
        self.parking=Parking()
        self.reset_anchor=False
        self.reanchors=0
        obs=super().start(seed,reflected)
        # Every scenario begins with the same neutral command.
        self.rows=list(references(self.rows))
        return obs

    def parking_feature(self,raw,ref):
        if self.parking.update(self.age,parked(raw,ref),self.odom,self.pitch_rate,self.hw.gyro[2]):
            self.odom_origin=None
            self.reset_anchor=True
            self.reanchors+=1
        return super().parking_feature(raw,ref)

    def predict(self,s,command,memory,*,gain):
        if self.reset_anchor:
            # The observation already uses the new origin. Change the reward
            # anchor on this action only, keeping the previous step causal.
            memory.local=replace(memory.local,motion=replace(memory.local.motion,anchor=None))
            self.reset_anchor=False
        target,memory=predict(s,command,self.rows[self.age][1],memory,gain=gain)
        if self.parking.recovering:
            weights=list(memory.weights)
            for k,value in ((2,1.),(3,.8),(4,.5),(5,1.),(6,.2),(7,.4),(13,.05)):
                weights[k]=value
            memory.weights=tuple(weights)
        return target,memory
