"""1xx differentiable short rollouts. SI, body X forward, positive pitch nose down."""
import math
from scene_103 import Sensors
from mujoco_model import load_parameters
import torch
from dynamics_101 import Dynamics, State, skew, mv
from tire_102 import Tire, floor
from drive_101 import Drive
from policy_100 import History, Policy


def angles(s):
    r=s.rotation
    return torch.stack((torch.atan2(-r[:,2,0],r[:,2,1:].norm(dim=1)),
                        torch.atan2(r[:,2,1],r[:,2,2]),torch.atan2(r[:,1,0],r[:,0,0])),1)


class World:
    def plant(self,pitch):
        model=Dynamics().to(pitch)
        return model,Tire(model)

    def __init__(self,pitch,speed=None,rate=None,scale=None,gain=None,terrain=floor,bias=None,initial_height=None):
        self.m,self.t=self.plant(pitch)
        m=self.m
        self.odometry_radius=self.t.radius-self.t.sag
        self.fixed_phase=False
        self.terrain=terrain
        self.scale=scale
        self.battery=self.mu=self.stiffness=None
        self.bias=0 if bias is None else bias
        b=len(pitch)
        z=pitch.new_zeros(b,2)
        q=m.inverse(z,z+.100 if initial_height is None else z+initial_height[:,None])
        R=torch.matrix_exp(skew(m.eye[1]*pitch[:,None]))
        xyz=m.eye[2]*(self.t.radius-self.t.sag)-mv(R,m.links(q)[0][:,-1])
        xyz[:,1]=0
        v=pitch.new_zeros(b,12)
        if speed is not None:
            v[:,0]=speed
            v[:,10:]=speed[:,None]/(self.t.radius-self.t.sag)
        if rate is not None:
            v[:,4]=rate
        self.s=State(xyz,R,q,z,v)
        self.drive=Drive(m,self.s,gain_scale=gain)
        self.mem=self.t.preload(m,self.s,terrain=terrain)
        self.hist=History()
        self.old=pitch.new_zeros(b,6)
        self.old[:,2]=-.4 if initial_height is None else (initial_height-.11)/.025
        self.delayed=self.s
        self.sensors=Sensors(self.s,load_parameters()["imu"],self.bias)
        self.odo=pitch*0
        self.heading=pitch*0
        self.cross=pitch*0
        self.prev=pitch.new_zeros(b,4)
        self.stop=pitch*0
        self.fall=torch.zeros_like(pitch,dtype=torch.bool)
        self.air=self.fall[:,None].expand(-1,2)

    def observe(self,cmd):
        s=self.s
        p,r,gyro,wheel=self.sensors.sample(self.delayed)
        wx,wy,wz=gyro.unbind(1)
        u,w,h,l=cmd.unbind(1)
        v=wheel.mean(1)*self.odometry_radius
        self.odo=self.odo+.005*v
        self.stop=torch.where((u==0)&(self.prev[:,0]!=0),self.odo,self.stop)
        park=torch.where(u==0,self.odo-self.stop,0.)
        self.heading=self.heading+.005*(wz-self.prev[:,1])
        self.cross=self.cross+.005*v*self.heading.sin()
        d=self.drive
        x1,x2=d.x.unbind(1)
        h1,h2=d.h.unbind(1)
        f=torch.stack((p/.15,wy/2,r/.15,wx/2,wz/2,wheel[:,0]/20,wheel[:,1]/20,
                       ((h1+h2)*.5-.1)/.025,(h1-h2)/.034,park/.15,u/.5,w/2,(h-.1)/.025,l/.2,
                       *self.old.unbind(1),(x1+x2)/.01,(x1-x2)/.01,self.heading/.6,self.cross/.2,
                       (u==0).float(),self.prev[:,0]/.5,self.prev[:,1]/2,p*0+(.5 if self.fixed_phase else (d.tick%20)/15)),1)
        self.prev=cmd
        return self.hist.push(f.clamp(-5,5))

    def advance(self,action,wrench=None):
        self.old=action
        for k in range(5):
            if hasattr(self.sensors,'capture'):
                self.sensors.capture(self.s)
            if k==4:
                self.delayed=self.s
            self.s,self.mem,patch=self.t.step(self.m,self.s,self.drive,self.mem,action if k==0 else None,
                                           scale=self.scale,terrain=self.terrain,external=wrench,
                                           battery=self.battery,mu=self.mu,stiffness=self.stiffness)
        # Keep accumulated float32 rotations orthonormal on long replays.
        R=self.s.rotation
        x=torch.nn.functional.normalize(R[:,:,0])
        z=torch.nn.functional.normalize(torch.linalg.cross(x,R[:,:,1]))
        self.s=self.s._replace(rotation=torch.stack((x,torch.linalg.cross(z,x),z),2))
        # Sample shell corners, crank/rod ends and centres. Body strikes terminate trials.
        pos,_,_,_,axes=self.m.links(self.s.hip)
        offsets=axes*pos.new_tensor([.03]*4+[.05]*4)[None,:,None]
        links=pos[:,3:11]
        half=pos.new_tensor([[.03,.0725,.0235],[.0225,.025,.0235],[.0125,.025,.0235]])
        corners=torch.cartesian_prod(*([pos.new_tensor([-1.,1.])]*3))
        hull=(pos[:,:3,None]+half[:,None]*corners).flatten(1,2)
        pts=torch.cat((hull,links,links+offsets,links-offsets),1)
        world=self.s.xyz[:,None]+mv(self.s.rotation[:,None],pts)
        world=world-pos.new_tensor([0.,0.,1.])*pos.new_tensor([0.]*24+([.007]*4+[.006]*4)*3)[None,:,None]
        hit=self.terrain(world[:,None])[0].flatten(1).amax(1)>0
        self.fall=self.fall|hit
        self.air=patch.force_n.sum((2,3))<.01
        self.fall=self.fall|(self.s.rotation[:,2,2]<math.cos(.65))
        return self.s
