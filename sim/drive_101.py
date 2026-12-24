"""Differentiable electrical and servo loads at a 1 ms integration step."""
import math
import torch
from mujoco_model import load_parameters


class Drive:
    dt=.001

    def __init__(self,model,state,params=None,gain_scale=None):
        self.model=model
        self.a=a=(load_parameters() if params is None else params)['actuation']
        self.tick=0
        self.delay=round(a['command_delay_s']/self.dt)
        if not 0<=self.delay<5:
            raise ValueError('current command pipeline expects less than 5 ms delay')
        self.gain=a['wheel_torque_per_v_nm']
        if gain_scale is not None:
            if gain_scale.shape!=state.axle.shape or not (gain_scale>0).all():
                raise ValueError('expected positive left/right gains')
            self.gain=self.gain*gain_scale
        self.offset=state.hip.new_tensor(a['wheel_offsets_lr_v'])
        self.servo=state.hip
        pos=model.links(state.hip)[0][:,-2:]
        self.x=pos[:,:,0]
        self.h=-pos[:,:,2]
        self.target=state.hip
        self.volts=torch.zeros_like(state.axle)
        self.torque=torch.zeros_like(state.axle)

    def request(self,cmd):
        common=cmd[:,0:1]
        room=1-common.abs()
        self.volts=self.a['uq_max_v']*(common+cmd[:,1:2].clamp(-room,room)*self.model.direction)
        if self.tick%20!=self.delay:
            return
        center=.11+.025*cmd[:,2:3]
        margin=torch.minimum(center-.085,.135-center)
        side=self.model.arm*torch.sin(math.radians(12)*cmd[:,3:4])
        h=center+self.model.direction*side.clamp(-margin,margin)
        x=.005*(cmd[:,4:5]+cmd[:,5:6]*self.model.direction).clamp(-1,1)
        dh=.020*self.a['leg_speed_m_s']
        self.h=self.h+(h-self.h).clamp(-dh,dh)
        self.x=self.x+(x-self.x).clamp(-.0008,.0008)
        self.target=self.model.inverse(self.x,self.h)

    def demand(self,speed):
        d=torch.where(self.volts>=0,self.offset[...,0],self.offset[...,1])
        half=d.clamp(max=.5)
        delta=self.volts.abs()-d
        effective=torch.where(delta>=half,delta,(delta+half).relu().square()/(4*half))
        drag=(self.gain*(30/math.pi)/self.a['wheel_rpm_per_v']-self.model.drag[-2:]).relu()
        cap=self.a['wheel_torque_limit_nm']
        return (self.gain*self.volts.sign()*effective-drag*speed).clamp(-cap,cap)

    def servo_target(self):
        return self.target

    def step(self,state,action=None):
        if self.tick%5==0:
            if action is None or action.shape!=(len(state.hip),6):
                raise ValueError('new action required every 5 ms')
            self.pending=action.clamp(-1,1)
        elif action is not None:
            raise ValueError('off-clock action')
        if self.tick%5==self.delay:
            self.request(self.pending)
        a=self.a
        limit=self.dt*a['servo_speed_rad_s']
        self.servo=self.servo+(self.servo_target()-self.servo).clamp(-limit,limit)
        tau=a['servo_stiffness_nm_per_rad']*(self.servo-state.hip)-a['servo_damping_nm_per_rad_s']*state.velocity[:,6:10]
        cap=a['servo_torque_limit_nm']
        alpha=self.dt/(self.dt+a['wheel_torque_time_constant_s'])
        self.torque=self.torque+alpha*(self.demand(state.velocity[:,10:])-self.torque)
        self.tick+=1
        return torch.cat([tau.clamp(-cap,cap),self.torque],1)

    def detach(self):
        for key in ('target','pending','servo','torque','h','x','volts'):
            if hasattr(self,key):
                setattr(self,key,getattr(self,key).detach())
