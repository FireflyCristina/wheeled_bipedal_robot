"""Build the MJCF tree from measured dimensions and provisional parameters."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

PARAMETERS = Path(__file__).with_name("robot_parameters.json")
LEGS = ("left", "right")
JOINT_LIMITS = ((15,71), (15,64.5), (15,75), (15,75))


def load_parameters(path=PARAMETERS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def leg_angles(x, height, geometry):
    """Matching outward branch and signs of firmware v8_legs.h, output radians."""
    crank, rod = geometry["crank_m"], geometry["rod_m"]
    base = geometry["hip_spacing_m"]/2
    joints = []
    for pivot, branch in ((base,-1),(-base,1)):
        dx = x-pivot
        distance = np.hypot(dx,height)
        if not abs(rod-crank)<distance<rod+crank:
            raise ValueError("wheel center outside leg workspace")
        angle = np.arctan2(height, dx)+branch*np.arccos(
            np.clip((distance**2+crank**2-rod**2)/(2*crank*distance),-1,1))
        joints.append(angle if branch<0 else np.pi-angle)
    return np.asarray(joints)


def vector(values):
    return " ".join(f"{float(x):.10g}" for x in values)


def build_xml(params, slope=0., bumps=False):
    g, m, a = (params[k] for k in ("geometry","mass","actuation"))
    tree = ET.fromstring("""<mujoco model="wheel_leg_v9">
       <compiler angle="radian" inertiafromgeom="auto"/>
       <option timestep="0.001" integrator="implicitfast" iterations="80" tolerance="1e-9"/>
       <asset>
         <texture name="ground_tiles" type="2d" builtin="checker" width="128" height="128"
                  rgb1=".28 .32 .38" rgb2=".38 .43 .50"/>
         <material name="ground_mat" texture="ground_tiles" texrepeat="5 5" texuniform="true"
                   reflectance="0"/>
       </asset>
       <default>
         <joint damping="0.0015" armature="0.00001"/>
         <geom contype="2" conaffinity="1" condim="3" solref="0.008 1"/>
       </default>
       <worldbody>
         <light pos="0 0 2"/>
         <geom name="ground" type="plane" size="8 8 .1" contype="1" conaffinity="2"
               material="ground_mat" friction=".8 .005 .0001"/>
       </worldbody>
       <equality/><actuator/><sensor/>
    </mujoco>""")
    def element(parent, tag, **attributes):
        return ET.SubElement(parent,tag,{k:str(v) for k,v in attributes.items()})
    world = tree.find("worldbody")
    if slope:
        world.find("geom").set("quat",vector([np.cos(slope/2),0,-np.sin(slope/2),0]))
    if bumps:
        if slope:
            raise ValueError("Ridges require level ground")
        for index,x in enumerate((-.32,-.14,.14,.32)):
            element(world,"geom",name=f"ridge{index}",type="box",pos=vector([x,0,-.002]),
                    size=vector([.015,.7,.004 if abs(x)<.2 else .006]),contype=1,conaffinity=2,
                    rgba=".6 .5 .3 1")
    base = element(world,"body",name="chassis",pos=vector([0,0,g["home_height_m"]+g["wheel_radius_m"]]))
    element(base,"freejoint",name="base")
    # X forward, Y left. The shoulder is the step between head and tail.
    seam, z = g["shoulder_x_m"], g["shell_center_z_m"]
    head, tail, battery = (g[k+"_length_m"] for k in ("head","tail","battery"))
    area_fraction = head*g["head_width_m"]/(head*g["head_width_m"]+tail*g["tail_width_m"])
    dry = m["chassis_with_servos_kg"]
    # Three geoms on one rigid body. MuJoCo combines their masses and inertias.
    for section, name, x, mass, color in (
        ("head","chassis_shell",seam+head/2,dry*area_fraction,".80 .84 .88 1"),
        ("tail","tail_shell",seam-tail/2,dry*(1-area_fraction),".58 .67 .75 1"),
        ("battery","battery_case",seam-tail-battery/2,m["battery_kg"],".23 .33 .56 1"),
    ):
        dimensions = np.array([g[section+"_length_m"],g[section+"_width_m"],g["shell_height_m"]])
        element(base,"geom",name=name,type="box",size=vector(dimensions/2),
                pos=vector([x,0,z]),mass=mass,contype="6",rgba=color)
    if not seam-tail <= -g["hip_spacing_m"]/2 < seam < g["hip_spacing_m"]/2 <= seam+head:
        raise ValueError("Each hip must attach to its own chassis section")
    element(base,"site",name="imu",size=".004",pos=vector(params["imu"]["main_m"]))
    element(base,"site",name="imu_aux",size=".003",pos=vector(params["imu"]["aux_m"]))
    if params.get("adaptive"):
        payload = element(base,"body",name="payload",pos="0 0 .032")
        element(payload,"inertial",pos="0 0 0",mass=".02",diaginertia="1e-6 2e-6 2e-6")
    half_spacing = g["hip_spacing_m"]/2
    home = g["home_height_m"]
    angles = leg_angles(0,home,g)
    for side_index,side in enumerate(LEGS):
        side_sign = 1 if side=="left" else -1  # world x forward, y left, z up
        wheel_plane = side_sign*g["wheel_track_m"]/2
        front_plane = wheel_plane+side_sign*g["front_leg_wheel_offset_m"]
        rear_plane = wheel_plane+side_sign*g["rear_leg_wheel_offset_m"]
        for branch_index,branch in enumerate(("front","rear")):
            direction = 1 if branch=="front" else -1
            plane = front_plane if branch=="front" else rear_plane
            name = side+"_"+branch
            shell_edge = side_sign*g["head_width_m" if direction==1 else "tail_width_m"]/2
            thigh_plane = shell_edge+side_sign*g["hip_mount_m"]
            if not np.isclose(plane-thigh_plane,side_sign*g["knee_outset_m"],atol=1e-9,rtol=0):
                raise ValueError(f"{name} wheel track inconsistent with hip and knee offsets")
            pivot = np.array([direction*half_spacing,thigh_plane,0.])
            if abs(thigh_plane-shell_edge)>1e-6:
                mount = np.array([pivot[0],shell_edge,pivot[2]])
                element(base,"geom",name=name+"_hip_mount",type="capsule",
                        fromto=vector(np.r_[mount,pivot]),size=".006",mass="0",
                        contype="0",conaffinity="0",rgba=".60 .63 .68 1")
            angle = angles[branch_index]
            knee = g["crank_m"]*np.array([direction*np.cos(angle),0,-np.sin(angle)])
            shin_origin = knee+np.array([0,plane-thigh_plane,0])
            end = np.array([0,plane,-home])-pivot-shin_origin
            crank = element(base,"body",name=name+"_crank",pos=vector(pivot))
            low, high = np.deg2rad(JOINT_LIMITS[side_index*2+branch_index])-angle
            element(crank,"joint",name=name+"_hip",axis=f"0 {direction} 0",
                    range=vector([low,high]),damping=".015",armature=".00003")
            element(crank,"geom",name=name+"_arm",type="capsule",
                    fromto=vector(np.r_[np.zeros(3),knee]),size=g["crank_radius_m"],
                    mass=m["crank_each_kg"],rgba=".12 .55 .68 1")
            element(crank,"geom",name=name+"_knee_pin",type="cylinder",
                    fromto=vector(np.r_[knee,shin_origin]),size=".004",mass="0",
                    contype="0",conaffinity="0",rgba=".85 .39 .18 1")
            rod = element(crank,"body",name=name+"_rod",pos=vector(shin_origin))
            element(rod,"joint",name=name+"_knee",axis="0 1 0")
            element(rod,"geom",name=name+"_link",type="capsule",
                    fromto=vector(np.r_[np.zeros(3),end]),size=g["rod_radius_m"],
                    mass=m["rod_each_kg"],rgba=".80 .65 .24 1")
            element(rod,"site",name=name+"_tip",pos=vector(end),size=".003")
            element(tree.find("actuator"),"position",name=name+"_servo",joint=name+"_hip",
                    kp=a["servo_stiffness_nm_per_rad"],kv=a["servo_damping_nm_per_rad_s"],
                    ctrlrange=vector([low,high]),
                    forcerange=vector([-a["servo_torque_limit_nm"],a["servo_torque_limit_nm"]]))
            if branch=="front":
                center = end+np.array([0,wheel_plane-front_plane,0])
                rear_mount = end+np.array([0,rear_plane-front_plane,0])
                # The transverse axle is aligned with the hinge axes. Its
                # lumped mass is in the wheel. Close the loop at the inner bearing.
                element(rod,"site",name=side+"_rear_bearing",pos=vector(rear_mount),size=".003")
                if abs(rear_plane-front_plane)>1e-6:
                    element(rod,"geom",name=side+"_transverse_axle",type="capsule",
                            fromto=vector(np.r_[end,rear_mount]),size=".004",
                            mass="0",contype="0",conaffinity="0",rgba=".48 .49 .51 1")
                wheel = element(rod,"body",name=side+"_wheel",pos=vector(center))
                # Net bench curve already accounts for unresolved shaft losses.
                element(wheel,"joint",name=side+"_axle",axis="0 1 0",damping=".0004",frictionloss="0",
                        armature=str(a.get("axle_armature_kg_m2",.00002)))
                element(wheel,"geom",name=side+"_tire",type="cylinder",
                        size=vector([g["wheel_radius_m"],g["wheel_width_m"]/2]),
                        quat=".7071067812 .7071067812 0 0",
                        solref=f"{params['contact'].get('wheel_time_s',.008)} 1",
                        friction=f"{params['contact']['wheel_friction']} .005 .0001",priority="1",
                        mass=m["wheel_each_kg"],conaffinity="5",rgba=".13 .13 .15 1")
                element(tree.find("actuator"),"motor",name=side+"_motor",joint=side+"_axle",
                        ctrlrange=vector([-a["wheel_torque_limit_nm"],a["wheel_torque_limit_nm"]]))
        element(tree.find("equality"),"connect",name=side+"_loop",
                site1=side+"_rear_bearing",site2=side+"_rear_tip",solref="0.004 1")
        element(tree.find("sensor"),"jointvel",name=side+"_encoder",joint=side+"_axle")
    element(tree.find("sensor"),"gyro",name="body_gyro",site="imu")
    element(tree.find("sensor"),"accelerometer",name="body_accelerometer",site="imu")
    ET.indent(tree)
    return ET.tostring(tree,encoding="unicode")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--params",type=Path,default=PARAMETERS)
    cli.add_argument("--out",type=Path,default=Path(".pio/wheel-leg.xml"))
    options = cli.parse_args()
    options.out.parent.mkdir(parents=True,exist_ok=True)
    options.out.write_text(build_xml(load_parameters(options.params)),encoding="utf-8")
