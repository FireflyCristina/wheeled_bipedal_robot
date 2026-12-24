"""Reduced coordinates, world linear and chassis angular velocities.
No contact law here. Inputs are joint torques and world wrenches at body COMs.
"""
from typing import NamedTuple
import torch
from mechanics_100 import Mechanism


def skew(v):
    x,y,z=v.unbind(-1)
    o=torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*v.shape[:-1],3,3)


def mv(a,b):
    return (a@b.unsqueeze(-1)).squeeze(-1)


class State(NamedTuple):
    xyz: torch.Tensor
    rotation: torch.Tensor
    hip: torch.Tensor
    axle: torch.Tensor
    velocity: torch.Tensor


class Dynamics(Mechanism):
    def terms(self,state,scale=None,battery=None):
        _,R,q,_,v=state
        n=len(q)
        omega=v[:,3:6]
        u=v[:,6:]
        mass,pos,I,j,rates,A=self.bodies(q,scale,battery)
        # Twice differentiate the rod-length constraints at zero hip acceleration.
        pivot=torch.stack((self.half*self.direction.repeat(2),self.lateral[:4],self.lateral[:4]*0),1)
        crank_acc=-2*(pos[:,3:7]-pivot)*u[:,:4,None].square()
        rod=2*(pos[:,-2:,[0,2]][:,:,None]-pos[:,7:11,[0,2]].reshape(n,2,2,2))
        spin_rod=mv(rates[:,7:11],u).reshape(n,2,2)
        knee=crank_acc[:,:,[0,2]].reshape(n,2,2,2)
        rhs=(rod*knee).sum(-1)-self.b**2*spin_rod.square()
        axle=torch.linalg.solve(rod,rhs.unsqueeze(-1)).squeeze(-1)
        relative=axle[:,:,None]-knee
        alpha=((rod[...,1]*relative[...,0]-rod[...,0]*relative[...,1])/self.b**2).flatten(1)
        axle3=torch.stack((axle[...,0],axle[...,0]*0,axle[...,1]),-1)
        jdot=torch.cat((pos[:,:3]*0,.5*crank_acc,.5*(crank_acc+axle3.repeat_interleave(2,1)),axle3),1)
        rdot=torch.cat((rates[:,:7,0]*0,alpha,alpha[:,::2]),1)
        adot=torch.cat((u[:,:4]*0,alpha,u[:,4:]*0),1)
        W=skew(omega)[:,None]
        axis=self.eye[:,1]
        Jw=axis[:,None]*rates[:,:,None,:]
        B=R.mT[:,None].expand(n,13,3,3)
        J=torch.cat([B,-skew(pos),j],-1)
        H=torch.cat([torch.zeros_like(B),self.eye.expand_as(B),Jw],-1)
        jmass=J.mT*mass[...,None,None]
        hinertia=H.mT@I
        rotor=torch.nn.functional.pad(A,(6,0))
        rotor_mass=rotor.mT*self.rotors
        M=(jmass@J+hinertia@H).sum(1)+rotor_mass@rotor
        # Express acceleration of every COM relative to free fall in chassis axes.
        rel=mv(j,u[:,None])
        spin=mv(Jw,u[:,None])
        bias_v=mv(W,mv(W,pos)+2*rel)+jdot+9.81*R[:,None,2,:]
        bias_w=mv(W,spin)+rdot[...,None]*axis
        angular=omega[:,None]+spin
        gyro=torch.linalg.cross(angular,mv(I,angular))
        bias=(mv(jmass,bias_v)+mv(hinertia,bias_w)+mv(H.mT,gyro)).sum(1)
        bias=bias+mv(rotor_mass,adot)
        drag=mv(rotor.mT,self.drag*mv(A,u))
        return M,bias,drag,J,H

    def acceleration(self,state,torques,wrenches=None,scale=None,battery=None):
        M,bias,drag,J,H=self.terms(state,scale,battery)
        rhs=torch.nn.functional.pad(torques,(6,0))-bias-drag
        if wrenches is not None:
            if wrenches.shape!=(len(M),13,6):
                raise ValueError('expected per-body world force and moment [batch,13,6]')
            B=state.rotation.mT[:,None]
            rhs=rhs+(mv(J.mT,mv(B,wrenches[...,:3]))+
                     mv(H.mT,mv(B,wrenches[...,3:]))).sum(1)
        return torch.linalg.solve(M,rhs.unsqueeze(-1)).squeeze(-1)

    def step(self,state,torques,dt=.001,**kwargs):
        if dt<=0:
            raise ValueError('positive dt required')
        v=state.velocity+dt*self.acceleration(state,torques,**kwargs)
        hip=state.hip+dt*v[:,6:10]
        self.check(hip)
        return State(state.xyz+dt*v[:,:3],state.rotation@torch.linalg.matrix_exp(skew(dt*v[:,3:6])),
                     hip,state.axle+dt*v[:,10:],v)
