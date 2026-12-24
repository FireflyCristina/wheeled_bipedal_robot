"""Shared hardware balance estimator and variable rigid payload for MuJoCo."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import math
import mujoco
import numpy as np


@lru_cache
def library():
    dll = ct.CDLL(str(Path(".pio/adaptive.dll").resolve()))
    dll.adapt.argtypes = [ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_float]*5+[ct.POINTER(ct.c_float)]
    dll.adapt.restype = None
    return dll


@lru_cache
def turn_boost():
    dll = ct.CDLL(str(Path(".pio/turn_boost.dll").resolve()))
    dll.boost.argtypes = [ct.c_float]*6
    dll.boost.restype = ct.c_float
    return dll.boost


class Coordination:
    def __init__(self):
        dll = library()
        self.state = ct.create_string_buffer(dll.coordinationSize())
        self.out = (ct.c_float*3)()
        self.step = dll.coordinate
        self.step.argtypes = [ct.c_void_p]+[ct.c_float]*11+[ct.POINTER(ct.c_float)]
        self.step.restype = None

    def apply(self,env,a):
        self.step(self.state,1/env.hz,env.command[1],-env.hw.gyro[2],env.pitch_rate,
                  env.roll_est+env.adaptive.roll_bias,env.pitch_est+env.adaptive.bias,
                  env.command[0],*env.command[2:],*a[2:],self.out)
        a[1] += self.out[0]/6.5
        a[2] = (self.out[1]-110)/25
        a[3] = self.out[2]/12


class HeadingHold:
    def __init__(self):
        dll = library()
        self.state = ct.create_string_buffer(dll.headingSize())
        self.volts = ct.c_float()
        self.error = 0.
        self.hold = dll.hold
        self.hold.argtypes = [ct.c_void_p]+[ct.c_float]*8+[ct.POINTER(ct.c_float)]
        self.hold.restype = ct.c_float

    def update(self, env, distance):
        self.error = self.hold(self.state,1/env.hz,distance,-env.hw.gyro[2],env.pitch_rate,
            env.roll_est+env.adaptive.roll_bias,env.pitch_est+env.adaptive.bias,
            *env.command[:2],ct.byref(self.volts))


class Adaptive:
    def __init__(self, env, options):
        rng = env.np_random
        self.state = ct.create_string_buffer(library().stateSize())
        self.output = (ct.c_float*2)()
        self.bias = math.radians(options.get("bias",rng.uniform(-3,3)))
        self.roll_bias = math.radians(options.get("roll_bias",rng.uniform(-1,1)))
        self.enabled = options.get("adapt",True)
        self.drive_assist = options.get("drive_assist",True)
        self.trim = self.boost = 0.
        self.position = options.get("offset",[rng.uniform(-.055,.045),rng.uniform(-.02,.02),.032])
        self.events = dict(options.get("events",{}))
        self.load(env,options.get("kg",rng.choice([0,.01,.02,.03,.05])))

    def load(self, env, mass):
        body = env.model.body("payload")
        body.pos[:] = self.position
        body.mass[0] = max(1e-7,mass)
        body.inertia[:] = body.mass[0]*np.array([.00005,.0001,.0001])
        # Use scratch data because mj_setConst operates at the reference pose.
        mujoco.mj_setConst(env.model,mujoco.MjData(env.model))
        mujoco.mj_forward(env.model,env.data)

    def update(self, env):
        if env.age in self.events:
            self.load(env,self.events[env.age])
        library().adapt(self.state,env.age==0,int(not np.any(env.command[:2])),env.odom,
                        math.degrees(env.pitch_est+self.bias),math.degrees(env.pitch_rate),
                        *env.hw.omega[::-1],self.output)
        if self.enabled:
            self.trim = math.radians(self.output[0])
            self.boost = self.output[1]
