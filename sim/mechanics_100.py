"""Batched closed chains in the chassis frame (x forward, y left, z up).
Hip order LF, LR, RF, RR. Absolute outward crank angles, radians.
Body order: head, tail, battery, four cranks, four rods, left/right tires.
"""
import torch
from torch import nn
from mujoco_model import load_parameters, JOINT_LIMITS


def capsule(length,r):
    # Principal moments per unit mass for a cylinder with two hemispheres.
    w=length/(length+4*r/3)
    axial=w*r*r/2+(1-w)*.4*r*r
    radial=w*(length**2/12+r*r/4)+(1-w)*(.25*length**2+.375*length*r+.4*r*r)
    return axial,radial


def normal(a):
    return torch.stack((-a[...,1],a[...,0]),-1)


NOMINAL_FOOTPRINT_M = .020  # measured longitudinal contact length at nominal load


class Mechanism(nn.Module):
    def __init__(self,params=None):
        super().__init__()
        p=load_parameters() if params is None else params
        self.g=g=p['geometry']
        m=p['mass']
        def const(key,x):
            self.register_buffer(key,torch.as_tensor(x,dtype=torch.float64))
        self.a,self.b=g['crank_m'],g['rod_m']
        self.half=g['hip_spacing_m']/2
        self.arm=g['wheel_track_m']/2
        self.radius=g['wheel_radius_m']
        const('limits',torch.deg2rad(torch.tensor(JOINT_LIMITS,dtype=torch.float64)))
        const('direction',[1,-1])
        const('eye',torch.eye(3,dtype=torch.float64))
        const('basis',torch.eye(6,dtype=torch.float64))
        a,b=g['head_length_m'],g['tail_length_m']
        s=g['shoulder_x_m']
        z=g['shell_center_z_m']
        l=g['battery_length_m']
        const('fixed',[[s+a/2,0,z],[s-b/2,0,z],[s-b-l/2,0,z]])
        area=a*g['head_width_m']
        head=m['chassis_with_servos_kg']*area/(area+b*g['tail_width_m'])
        const('masses',[head,m['chassis_with_servos_kg']-head,m['battery_kg']]+
              [m['crank_each_kg']]*4+[m['rod_each_kg']]*4+[m['wheel_each_kg']]*2)
        dims=torch.tensor([[g[k+'_length_m'],g[k+'_width_m'],g['shell_height_m']]
                           for k in ('head','tail','battery')],dtype=torch.float64)
        const('boxes',torch.diag_embed((dims.square().sum(1,keepdim=True)-dims.square())/12))
        planes=[self.arm+g[k+'_leg_wheel_offset_m'] for k in ('front','rear')]
        cranks=[g[k+'_width_m']/2+g['hip_mount_m'] for k in ('head','tail')]
        const('lateral',cranks+[-x for x in cranks]+planes+[-x for x in planes]+[self.arm,-self.arm])
        moments=[capsule(self.a,g['crank_radius_m'])]*4+[capsule(self.b,g['rod_radius_m'])]*4
        const('principal',moments)
        ir=(3*self.radius**2+g['wheel_width_m']**2)/12
        const('wheel_I',torch.diag(torch.tensor([ir,self.radius**2/2,ir],dtype=torch.float64)))
        const('rotors',[.00003]*4+[.00001]*4+[p['actuation'].get('axle_armature_kg_m2',.00002)]*2)
        const('drag',[.015]*4+[.0015]*4+[.0004]*2)

    def inverse(self,x,h):
        """Both inputs [batch,2], wheel center x and distance below chassis."""
        d=self.direction
        dx=x[...,None]*d-self.half
        height=h[...,None].expand_as(dx)
        length=torch.hypot(dx,height)
        cosine=(length.square()+self.a**2-self.b**2)/(2*self.a*length)
        if not (torch.isfinite(cosine)&(cosine.abs()<1)&(height>0)).all():
            raise ValueError('unreachable or singular wheel position')
        q=(torch.atan2(height,dx)-torch.acos(cosine)).flatten(1)
        self.check(q)
        return q

    def check(self,q):
        if q.ndim!=2 or q.shape[-1]!=4 or not ((q>=self.limits[:,0])&(q<=self.limits[:,1])).all():
            raise ValueError('invalid hip angles or calibrated range exceeded')

    def links(self,q):
        """Exact branch intersection and first derivatives, no numerical IK."""
        n=len(q)
        a=q.reshape(n,2,2)
        d=self.direction
        arm=self.a*torch.stack((d*a.cos(),-a.sin()),-1)
        piv=self.half*torch.stack((d,d*0),-1)
        knee=piv+arm
        gap=knee[:,:,0]-knee[:,:,1]
        dist2=gap.square().sum(-1,keepdim=True)
        if not ((dist2>1.e-12)&(dist2<4*self.b**2-1.e-12)).all():
            raise ValueError('closed chain singularity')
        wheel=knee.mean(2)-normal(gap)*(self.b**2/dist2-.25).sqrt()
        rod=wheel[:,:,None]-knee
        crank_rate=self.basis[:4].view(2,2,6)*d[:,None]
        dk=-normal(arm)[...,None]*crank_rate[:, :,None,:]
        # Each fixed-length rod imposes rod . (wheel_velocity - knee_velocity) = 0.
        dw=torch.linalg.solve(rod,(rod[...,None,:]@dk).squeeze(-2))
        rel=dw[:,:,None]-dk
        rod_rate=-(normal(rod)[...,None,:]@rel).squeeze(-2)/self.b**2
        rates=torch.cat([q.new_zeros(n,3,6),crank_rate.reshape(1,4,6).expand(n,-1,-1),
                         rod_rate.flatten(1,2),rod_rate[:,:,0]+self.basis[4:]],1)
        passive=rod_rate.flatten(1,2)-crank_rate.reshape(1,4,6)
        mapping=torch.cat([self.basis[:4].expand(n,-1,-1),passive,self.basis[4:].expand(n,-1,-1)],1)
        xz=torch.cat([(piv+.5*arm).flatten(1,2),(knee+.5*rod).flatten(1,2),wheel],1)
        pos=torch.stack([xz[...,0],self.lateral.expand(n,-1),xz[...,1]],-1)
        pos=torch.cat([self.fixed.expand(n,-1,-1),pos],1)
        j=torch.cat([.5*dk.flatten(1,2),(dk+.5*rel).flatten(1,2),dw],1)
        jac=torch.stack([j[:,:,0],torch.zeros_like(j[:,:,0]),j[:,:,1]],2)
        jac=torch.cat([q.new_zeros(n,3,3,6),jac],1)
        axes=torch.cat([arm.flatten(1,2)/self.a,rod.flatten(1,2)/self.b],1)
        axes=torch.stack((axes[...,0],torch.zeros_like(axes[...,0]),axes[...,1]),2)
        return pos,jac,rates,mapping,axes

    def bodies(self,q,scale=None,battery=None):
        self.check(q)
        pos,jac,rates,mapping,axes=self.links(q)
        mass=self.masses.expand(len(q),-1)
        if scale is not None:
            if scale.shape!=mass.shape or not (scale>0).all():
                raise ValueError('expected 13 positive component multipliers per sample')
            mass=mass*scale
        if battery is not None:
            if battery.shape!=(len(q),3):
                raise ValueError('battery offset must have shape [batch,3]')
            pos=torch.cat((pos[:,:2],pos[:,2:3]+battery[:,None],pos[:,3:]),1)
        axial,radial=self.principal.T
        rods=radial[:,None,None]*self.eye+(axial-radial)[:,None,None]*(axes[...,None]*axes[...,None,:])
        inertia=torch.cat([self.boxes.expand(len(q),-1,-1,-1),rods,
                           self.wheel_I.expand(len(q),2,-1,-1)],1)*mass[...,None,None]
        return mass,pos,inertia,jac,rates,mapping

    def center(self,q,scale=None,battery=None):
        mass,pos,*_=self.bodies(q,scale,battery)
        return (mass[...,None]*pos).sum(1)/mass.sum(1,keepdim=True)
