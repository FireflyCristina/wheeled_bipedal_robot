"""Causal estimator shared by training and replay. See src/observer_068.h."""
from math import atan2, cos, sin, hypot
import numpy as np

HALF_TRACK = .0825
SAG = .0024  # unloaded nominal static compression, m
LEG_TAU = .020


class Observer:
    def __init__(self):
        self.pitch = self.roll = 0.  # positive nose down, right down
        self.dp = self.dr = self.yaw_rate = 0.
        self.h = np.full(2,.100)
        self.x = np.zeros(2)

    def imu(self,gyro,acc,dt,speed):
        p,q,r = gyro
        sr,cr = sin(self.roll),cos(self.roll)
        self.dp = q*cr-r*sr
        self.yaw_rate = -(q*sr+r*cr)/max(.65,cos(self.pitch))
        self.dr = p-self.yaw_rate*sin(self.pitch)
        pitch = self.pitch+dt*self.dp
        roll = self.roll+dt*self.dr
        # Remove the estimated centripetal acceleration in body axes.
        ax,ay,az = acc
        lateral = max(-3.,min(3.,speed*self.yaw_rate))
        ay += lateral*cr
        az -= lateral*sr
        ep = -atan2(ax,hypot(ay,az))-pitch
        er = atan2(ay,az)-roll
        # A horizontal acceleration can leave |a| almost unchanged. Use
        # gravity-direction disagreement and motion as additional gates.
        dynamic = (abs(ax*ax+ay*ay+az*az-9.81**2)>11.55 or
                   abs(speed)>.06 or abs(self.yaw_rate)>.2 or
                   abs(self.dp)>.2 or abs(self.dr)>.2 or max(abs(ep),abs(er))>.06)
        gain = dt/((3. if dynamic else .35)+dt)
        self.pitch = pitch+gain*max(-.12,min(.12,ep))
        self.roll = roll+gain*max(-.12,min(.12,er))

    def legs(self,h,x):
        # Integrate the previous servo frame, never a future setpoint.
        self.h += (.005/LEG_TAU)*(h-self.h)
        self.x += (.005/LEG_TAU)*(x-self.x)

    def features(self,trim):
        return (trim-self.pitch,-self.dp,self.roll,self.dr,self.yaw_rate,
                .5*(self.h[0]+self.h[1])-SAG-.1,
                (self.h[0]-self.h[1])/(2*HALF_TRACK),
                .5*(self.x[0]+self.x[1]),.5*(self.x[0]-self.x[1]))
