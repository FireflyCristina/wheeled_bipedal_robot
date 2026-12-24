"""Pitch cost for 104 S0. Absolute angles in radians, nose down positive."""
import math
import torch

REWARD = dict(name='pitch_bands_v1', trim='instantaneous_com_axle',
              free_deg=[5., 10., 15.], danger_deg=18., rate=[.025, .020, .015],
              soft_weight=.55, soft_deg=15., danger_scale_rad=.09)


def mechanical_trim(model, state, scale=None, battery=None):
    # Same gravity projection as rolling_kinematics.equilibrium_pitch.
    # All quantities here are in chassis coordinates, including both wheel centers.
    mass,pos,*_=model.bodies(state.hip,scale,battery)
    com=(mass[...,None]*pos).sum(1)/mass.sum(1,keepdim=True)
    x,y,z=(com-pos[:,-2:].mean(1)).unbind(1)
    roll=torch.atan2(state.rotation[:,2,1],state.rotation[:,2,2])
    return torch.atan2(-x,y*roll.sin()+z*roll.cos())


def axis_duration(v,u,quiet,acc,brake):
    # Time to reach the constant S0 command, including braking through zero.
    reverse=v*u<0
    ramp=(u-v).abs()/torch.where(u.abs()<v.abs(),brake,acc)
    seconds=torch.where(reverse,v.abs()/brake+u.abs()/acc,ramp)
    return torch.where((u-v).abs()>quiet,seconds,0.)


def schedule(v0,w0,cmd):
    """Precompute the transition from the sampled initial velocities to the command.
    The policy cannot prolong the relaxed band by intentionally missing the target.
    """
    u,w=cmd[:,:2].unbind(1)
    seconds=torch.maximum(axis_duration(v0,u,.03,1.5,1.8),
                          axis_duration(w0,w,.10,5.,6.))
    return torch.where(seconds>0,seconds+.1,0.)


def band(parked,until,seconds):
    transient=seconds<until
    free=torch.where(transient,REWARD['free_deg'][2],
                     torch.where(parked,REWARD['free_deg'][0],REWARD['free_deg'][1]))
    rate=torch.where(transient,REWARD['rate'][2],
                     torch.where(parked,REWARD['rate'][0],REWARD['rate'][1]))
    return free,rate


def pitch_cost(pitch,trim,dp,free_deg,rate):
    deviation=(pitch-trim).abs()
    soft=(deviation-torch.deg2rad(free_deg)).relu()/math.radians(REWARD['soft_deg'])
    danger=(deviation-math.radians(REWARD['danger_deg'])).relu()/REWARD['danger_scale_rad']
    return REWARD['soft_weight']*soft.square()+rate*dp.square()+danger.square()
