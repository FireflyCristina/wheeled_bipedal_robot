"""Rigid rolling constraints for a free base, using world-frame coordinates."""
import math
import mujoco as mj
import numpy as np


def rolling_translation(model, data, wheels, radius, normal=(0.,0.,1.)):
    """Infer hip translation with known angular and joint rates, after mj_fwdPosition.

    Evaluate material velocity at the bottom of each tire's center plane.
    The Jacobian includes carrier-link rotation, joint travel and yaw. The
    mean solves both contacts in least squares when the sensors disagree.
    """
    normal = np.asarray(normal, dtype=float)
    normal = normal/np.linalg.norm(normal)
    jac = np.empty((3,model.nv))
    estimates = []
    for wheel in wheels:
        axis = data.xmat[wheel].reshape(3,3)[:,1]
        radial = normal-axis*np.dot(axis,normal)
        length = np.linalg.norm(radial)
        if length < 1e-6:
            raise ValueError("Wheel axis is perpendicular to the support plane")
        point = data.xpos[wheel]-radius*radial/length
        mj.mj_jac(model,data,jac,None,point,int(wheel))
        estimates.append(-jac[:,3:] @ data.qvel[3:])
    return np.mean(estimates,axis=0)


def equilibrium_pitch(data,chassis,wheels):
    """Gravity reference for the current leg geometry and payload, in radians."""
    lever = data.subtree_com[chassis]-data.xpos[wheels].mean(axis=0)
    rotation = data.xmat[chassis].reshape(3,3)
    x,y,z = rotation.T @ lever
    roll = math.atan2(rotation[2,1],rotation[2,2])
    return math.atan2(-x,y*math.sin(roll)+z*math.cos(roll))
