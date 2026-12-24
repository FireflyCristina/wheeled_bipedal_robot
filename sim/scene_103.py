"""Batched height field, finite raised block and off-centre force pulses."""
import torch
from dynamics_101 import mv


class Ground:
    def __init__(self,params):
        # amplitude, spatial frequencies, phase, block centre, half sizes, rise
        self.params=params

    def surface(self,x,y):
        a,k,j,p,c,d,w,b,h=self.params[:,:,None,None].unbind(1)
        u=k*x+j*y+p
        v=k*.57*x-j*y
        z=a*(u.sin()-p.sin()+.4*v.sin())
        dx=a*k*(u.cos()+.228*v.cos())
        dy=a*j*(u.cos()-.4*v.cos())
        return z,dx,dy,x-c,y-d,w,b,h

    def __call__(self,points):
        x,y,z=points.unbind(-1)
        base,gx,gy,X,Y,w,b,h=self.surface(x,y)
        norm=(1+gx.square()+gy.square()).sqrt()
        depth=(base-z)/norm
        normal=torch.stack((-gx,-gy,torch.ones_like(z)),-1)/norm[...,None]
        sx,sy=w-X.abs(),b-Y.abs()
        side=torch.minimum(sx,sy)
        inside=(side>=0)&(h>0)
        nx=torch.where(sx<=sy,X.sign(),0.)
        ny=torch.where(sx>sy,Y.sign(),0.)
        # For buried samples use the exposed foot of the wall, never sum two faces.
        dz=(base-z).relu()
        radius=(side.square()+dz.square()+1.e-18).sqrt()
        wall=inside&(radius<depth+h/norm)
        wall_n=torch.stack((nx*side,ny*side,dz),-1)/radius[...,None]
        n=torch.where(wall[...,None],wall_n,normal)
        dist=torch.where(inside,torch.where(wall,radius,depth+h/norm),depth)
        return dist.relu()[...,None],n


def pulses(ticks,start,duration,force,arm):
    t=torch.arange(ticks,device=start.device)[:,None,None]
    active=((t>=start)&(t<start+duration)).to(force)
    return (active[...,None]*torch.cat((force,arm),-1)[None]).contiguous()


def external(state,pulse):
    f,r=pulse.split(3,-1)
    torque=torch.linalg.cross(mv(state.rotation[:,None],r),f)
    return torch.nn.functional.pad(torch.cat((f,torque),-1).sum(1)[:,None],(0,0,0,12))


class Sensors:
    """Complementary attitude estimate, 5 ms sample, one ms readout delay."""
    def __init__(self,s,params,bias):
        self.xyz=s.xyz.new_tensor(params['main_m'])
        self.sigma=s.xyz.new_tensor(params['acc_sd_g'])*9.81
        self.gyro=s.xyz.new_tensor(params['gyro_sd_dps'])*.017453293
        self.v=self.local_speed(s)
        self.gravity=s.xyz.new_tensor([0.,0.,9.81])
        self.bias=bias
        self.up=s.rotation[:,2]
        self.encoder=s.axle
        self.wheel=s.axle*0
        self.last=None

    def local_speed(self,s):
        return s.velocity[:,:3]+mv(s.rotation,torch.linalg.cross(s.velocity[:,3:6],self.xyz.expand_as(s.xyz)))

    @staticmethod
    def noise(t):
        return torch.randn_like(t)

    def sample(self,s):
        v=self.local_speed(s)
        acc=mv(s.rotation.mT,(v-self.v)/.005+self.gravity)
        self.v=v
        self.acc=acc+self.sigma*self.noise(acc)
        omega=s.velocity[:,3:6]+self.gyro*self.noise(acc)
        if self.last is not None:
            predicted=self.up-.005*torch.linalg.cross((omega+self.last)*.5,self.up)
            self.up=torch.nn.functional.normalize(predicted+.002*self.acc/9.81)
        self.last=omega
        a=self.up
        pitch=torch.atan2(-a[:,0],a[:,1:].norm(dim=1))+self.bias
        roll=torch.atan2(a[:,1],a[:,2])
        quantum=6.283185307/4096
        enc=s.axle+((s.axle/quantum).round()*quantum-s.axle).detach()
        self.wheel=.65*(enc-self.encoder)/.005+.35*self.wheel
        self.encoder=enc
        return pitch,roll,omega,self.wheel
