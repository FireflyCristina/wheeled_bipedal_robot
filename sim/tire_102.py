"""Distributed tread model, SI. Memory follows material points, not ground cells."""
from dataclasses import dataclass
from typing import NamedTuple
import math
import torch
from dynamics_101 import mv
from mechanics_100 import NOMINAL_FOOTPRINT_M


class Memory(NamedTuple):
    relaxed: torch.Tensor       # normal relaxation, m
    shear: torch.Tensor         # tangential bristle displacement, world m

    def detach(self):
        return Memory(*(x.detach() for x in self))

    def reset(self,mask):
        if mask.dtype!=torch.bool or mask.shape!=self.relaxed.shape[:1]:
            raise ValueError('expected boolean batch mask')
        return Memory(*(torch.where(mask[:,None,None,None],torch.zeros_like(x),x) for x in self))


class Patch(NamedTuple):
    lever: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    force_n: torch.Tensor
    shear_force: torch.Tensor
    slip: torch.Tensor


@dataclass(frozen=True)
class Material:
    length: float=NOMINAL_FOOTPRINT_M          # measured longitudinal footprint, assumed equal static loads
    load: float=.700*9.81/2
    viscous_s: float=.005       # provisional, not an identified damping coefficient
    transient: float=.45
    relaxation_s: float=.035
    shear_ratio: float=1.6
    shear_damping_s: float=.006
    mu: float=.8

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in vars(self).values()) or
            min(self.length,self.load,self.relaxation_s,self.shear_ratio)<=0 or
            min(self.viscous_s,self.shear_damping_s,self.transient,self.mu)<0):
            raise ValueError('invalid material')


def floor(points):
    z=points[...,2:3]
    n=torch.cat((torch.zeros_like(points[...,:2]),torch.ones_like(z)),dim=-1)
    return (-z).relu(),n


@dataclass(frozen=True)
class Step:
    """One transverse ledge at x=edge rising in +X. Union with the floor.
    Nearest exposed boundary once per material point, no buried floor faces.
    """
    edge: float
    height: float

    def __post_init__(self):
        if self.height<=0:
            raise ValueError('positive step height required')

    def __call__(self,points):
        x=points[...,0:1]-self.edge
        z=points[...,2:3]
        up=torch.ones_like(x)
        zero=torch.zeros_like(x)
        # Below the floor, the end of the riser is the nearest point on that face.
        dz=(-z).relu()
        radius=torch.linalg.vector_norm(torch.cat((x,dz),-1),dim=-1,keepdim=True)
        side=(x>=0)&(radius<self.height-z)
        safe=radius.clamp_min(1.e-12)
        nx=torch.where(side,torch.where(radius>0,-x/safe,-up),zero)
        nz=torch.where(side,dz/safe,up)
        depth=torch.where(x<0,-z,torch.where(side,radius,self.height-z))
        return depth.relu(),torch.cat((nx,zero,nz),dim=-1)


def wheels(model,state):
    R=state.rotation
    p,j,rates,_,axes=model.links(state.hip)
    off=p[:,-2:]
    u=state.velocity[:,6:]
    omega=state.velocity[:,None,3:6].expand_as(off)
    center=state.xyz[:,None]+mv(R[:,None],off)
    speed=state.velocity[:,None,:3]+mv(R[:,None],torch.linalg.cross(omega,off)+mv(j[:,-2:],u[:,None]))
    spin=mv(R[:,None],omega+mv(rates[:,-2:],u)[...,None]*model.eye[1])
    # Axle coordinates are relative to the front rods; include carrier rotation.
    front=axes[:,4::2]
    phase=state.axle+torch.atan2(-front[...,2],front[...,0])
    return center,speed,spin,R,phase


class Tire:
    """One quadrature rule per wheel. Shapes [batch,2,points,xyz] or [...,1]."""
    def __init__(self,model,rings=96,columns=5,material=Material()):
        if rings<8 or columns<1 or material.length>=2*model.radius:
            raise ValueError('invalid quadrature or contact length')
        self.material=material
        self.radius=r=model.radius
        self.rings,self.columns=rings,columns
        half=math.asin(material.length/(2*r))
        self.sag=r*(1-math.cos(half))
        # Integrate k*(R*cos(theta)-axle_height) over tread arc and width.
        # Analytic calibration stays fixed across quadrature resolutions.
        width=model.g['wheel_width_m']
        self.modulus=material.load/(2*width*r*r*(math.sin(half)-half*math.cos(half)))
        self.area=2*math.pi*r*width/(rings*columns)
        opts=dict(device=model.eye.device,dtype=model.eye.dtype)
        angle=2*math.pi*torch.arange(rings,**opts)/rings
        across=((torch.arange(columns,**opts)+.5)/columns-.5)*width
        # Stagger mirror pairs across the tread to avoid simultaneous facet
        # switches without inducing asymmetric roll or yaw on a flat surface.
        distance=(torch.arange(columns,**opts)-(columns-1)/2).abs()
        offset=torch.where(distance==0,0.,(distance*2-.5*(columns%2))/columns)
        self.theta=(angle[:,None]+offset*(2*math.pi/rings)).flatten()
        self.y=across.repeat(rings)

    def preload(self,model,state,*,terrain=floor):
        """Initialize at rest after a long hold. Use None for a fresh impact."""
        patch=self.loads(model,state,terrain=terrain)[2]
        return Memory(patch.depth,torch.zeros_like(patch.slip))

    def loads(self,model,state,memory=None,*,terrain=floor,dt=.001,mu=None,stiffness=None):
        return self.contact(*wheels(model,state),memory,terrain=terrain,dt=dt,mu=mu,stiffness=stiffness)

    def elastic_depth(self,depth):
        return depth

    def contact(self,center,speed,spin,rotation,phase,memory=None,*,terrain=floor,
                dt=.001,mu=None,stiffness=None):
        """No in-place state updates. Optional mu and stiffness scale have shape [B,2]."""
        if dt<=0:
            raise ValueError('invalid time step')
        for value,positive in ((mu,False),(stiffness,True)):
            if value is not None and (value.shape!=phase.shape or not torch.isfinite(value).all()
                                      or (value<=0 if positive else value<0).any()):
                raise ValueError('expected nonnegative friction and positive stiffness [batch,2]')
        mat=self.material
        theta=self.theta+phase[...,None]
        local=torch.stack((-self.radius*theta.sin(),self.y.expand_as(theta),-self.radius*theta.cos()),-1)
        arm=mv(rotation[:,None,None],local)
        depth,n=terrain(center[:,:,None]+arm)
        if memory is None:
            memory=Memory(torch.zeros_like(depth),torch.zeros_like(arm))
        if memory.relaxed.shape!=depth.shape or memory.shear.shape!=arm.shape:
            raise ValueError('contact memory incompatible with batch or resolution')
        k=self.modulus*self.area
        if stiffness is not None:
            k=k*stiffness[...,None,None]
        friction=mat.mu if mu is None else mu[...,None,None]
        lever=arm+depth*n
        vel=speed[:,:,None]+torch.linalg.cross(spin[:,:,None],lever)
        vn=(vel*n).sum(-1,keepdim=True)
        slip=vel-vn*n
        z=memory.relaxed+(depth-memory.relaxed)*(-math.expm1(-dt/mat.relaxation_s))
        pressure=self.elastic_depth(depth)+mat.transient*(depth-z)-mat.viscous_s*vn*(depth/self.sag).clamp(max=1.)
        fn=k*pressure.relu()*(depth>0)
        # Project old bristles onto the new tangent plane and return to the friction disk.
        trial=memory.shear-(memory.shear*n).sum(-1,keepdim=True)*n+dt*slip
        kt=k*mat.shear_ratio
        bound=friction*fn/kt
        def limit(displacement):
            size=torch.linalg.vector_norm(displacement,dim=-1,keepdim=True)
            return displacement*(bound/size.clamp_min(1.e-12)).clamp(max=1.)
        # Store only elastic deflection. Damping contributes to force but not memory.
        shear=limit(trial)
        ft=-kt*limit(shear+mat.shear_damping_s*slip)
        f=fn*n+ft
        loads=torch.cat((f.sum(2),torch.linalg.cross(lever,f).sum(2)),2)
        patch=Patch(lever,depth,n,fn,ft,slip)
        return torch.nn.functional.pad(loads,(0,0,11,0)),Memory(z,shear),patch

    def step(self,model,state,drive,memory,action=None,*,terrain=floor,external=None,
             scale=None,battery=None,mu=None,stiffness=None):
        load,next_memory,patch=self.loads(model,state,memory,terrain=terrain,dt=drive.dt,
                                          mu=mu,stiffness=stiffness)
        if external is not None:
            load=load+external
        next_state=model.step(state,drive.step(state,action),drive.dt,
                              wrenches=load,scale=scale,battery=battery)
        return next_state,next_memory,patch
