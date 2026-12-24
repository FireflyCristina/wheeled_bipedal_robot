"""Gymnasium flat-ground environment with wheel contact and closed legs."""
from collections import deque
import math

from hardware_profile import Hardware, remote_command, wheel_demand
from rolling_kinematics import equilibrium_pitch
from travel_config import settings
import gymnasium as gym
import mujoco
import numpy as np

from mujoco_model import JOINT_LIMITS, LEGS, build_xml, leg_angles, load_parameters
from reward import motion_reward, heading_cost, TurnWindow, performance_reward
from wheel_leg import ACTION, OBS, SCALE, DT, H_MIN, H_MAX, ROLL_MAX


class WheelLeg3D(gym.Env):
    travel_reference = settings.reference

    def __init__(self, params=None, task="mixed", robust=False, slope_deg=0., hz=50, history=1, bumps=False, park_odom=False, reward_version="v1",
                 parking_gain=None):
        if task not in ("mixed","stand"):
            raise ValueError("task must be mixed or stand")
        self.params = load_parameters() if params is None else params
        self.task = task
        self.pitch_limit_deg = 30.
        self.geometry = self.params["geometry"]
        self.actuation = self.params["actuation"]
        if hz not in (50,100,200) or not 1<=history<=10 or (hz!=50 and not robust):
            raise ValueError("Use robust mode for multi-rate simulation and 1..10 frames")
        self.reward_version = reward_version
        self.park_odom = park_odom
        self.parking_gain = parking_gain
        self.hz, self.history = hz,history
        self.set_motion_limits()
        self.frames = deque(maxlen=history)
        self.robust = robust
        self.hw = None
        self.slope = math.radians(slope_deg)
        builder = getattr(self,"scene_xml",build_xml)
        self.model = mujoco.MjModel.from_xml_string(builder(self.params,self.slope,bumps))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.substeps = round(1/hz/self.dt)
        self.delay = round(self.actuation["command_delay_s"]/self.dt)
        self.action_space = gym.spaces.Box(-1,1,(len(ACTION),),dtype=np.float32)
        self.observation_space = gym.spaces.Box(-8,8,(len(OBS)*history,),dtype=np.float32)
        self.chassis = self.model.body("chassis").id
        self.nominal_ipos = self.model.body_ipos[self.chassis].copy()
        self.wheel_bodies = [self.model.body(side+"_wheel").id for side in LEGS]
        self.wheel_ids = [self.model.geom(side+"_tire").id for side in LEGS]
        self.floor = self.model.geom("ground").id
        self.terrain = {self.floor}|{i for i in range(self.model.ngeom) if self.model.body_geomadr[0]<=i<self.model.body_geomadr[0]+self.model.body_geomnum[0]}
        self.chassis_colliders = {self.model.geom(name).id for name in ("chassis_shell","tail_shell","battery_case")}
        self.axles = [self.model.joint(side+"_axle").dofadr[0] for side in LEGS]
        self.dead = np.array(self.actuation["wheel_offsets_lr_v"])
        self.axle_damping = self.model.dof_damping[self.axles]
        self.axle_positions = [self.model.joint(side+"_axle").qposadr[0] for side in LEGS]
        self.motor_ids = [self.model.actuator(side+"_motor").id for side in LEGS]
        self.servo_ids = [self.model.actuator(f"{side}_{branch}_servo").id
                          for side in LEGS for branch in ("front","rear")]
        self.zero_angles = leg_angles(0,self.geometry["home_height_m"],self.geometry)
        # Respect the asymmetric calibrated servo windows at all requested heights.
        # Pick only the contiguous valid height band around 100 mm.
        heights = np.linspace(H_MIN,H_MAX,501)
        angles = np.rad2deg(np.array([np.tile(leg_angles(0,h,self.geometry),2) for h in heights]))
        limits = np.asarray(JOINT_LIMITS)
        valid = ((angles>=limits[:,0])&(angles<=limits[:,1])).all(axis=1)
        home = int(np.argmin(abs(heights-self.geometry["home_height_m"])))
        if not valid[home]:
            raise ValueError("home height outside calibrated servo window")
        left = right = home
        while left and valid[left-1]:
            left -= 1
        while right+1<len(heights) and valid[right+1]:
            right += 1
        self.height_bounds = heights[[left,right]]

    def set_motion_limits(self, expanded=False, heading=False, coordinated=False, reward_only=False):
        if reward_only and (coordinated or not heading):
            raise ValueError("Reward-only requires the unassisted heading profile")
        self.turn_boost_v = 0.
        self.reward_only = reward_only
        if coordinated and not (heading and expanded and self.params.get("adaptive")):
            raise ValueError("Coordination requires adaptive heading profile")
        self.coordinated = coordinated
        self.heading_enabled = heading
        self.expanded = expanded
        self.speed_limit = settings.speed_limit if expanded else .1575
        self.roll_limit = math.radians(12) if expanded else ROLL_MAX
        self.leg_arm = self.geometry["wheel_track_m"]/2 if expanded else .050

    def set_channels(self, channels, pace=None):
        if pace is None:
            pace = self.speed_limit/.0315
        cmd = remote_command(channels,pace,roll_max=self.roll_limit,arm=self.leg_arm)
        if np.any(self.command[:2]) and not np.any(cmd[:2]):
            self.anchor = self.data.qpos[:2].copy()
            self.odom = 0.
        self.fixed_command = True
        self.command = cmd
        if self.adaptive:
            self.adaptive.sync_command(self)
        return self._observe()

    def _command(self):
        if self.task=="stand":
            return np.array([0.,0.,self.geometry["home_height_m"],0.])
        if self.robust:
            return remote_command(self.np_random.uniform(200,1800,4))
        return np.array([self.np_random.uniform(-.27,.27),
                         self.np_random.uniform(-1.2,1.2),self.np_random.uniform(.093,.119),
                         self.np_random.uniform(-.10,.10)])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model,self.data)
        options = options or {}
        self.command = np.array(options["command"],dtype=float) if "command" in options else self._command()
        if self.command.shape!=(4,) or not np.all(np.isfinite(self.command)):
            raise ValueError("command must contain four finite SI values")
        self.fixed_command = "command" in options
        self.frames.clear()
        self.age = 0
        self.odom = 0.
        self.anchor = self.data.qpos[:2].copy()
        self.leg_height = np.full(2,self.geometry["home_height_m"])
        self.previous = np.array([0.,0.,-.4,0.])
        self.delay_line = deque([self.previous.copy() for _ in range(self.delay)])
        self.wheel_torque = np.zeros(2)
        self.pitch_est = 0.
        self.roll_est = 0.
        self.pitch_rate = 0.
        self.window = TurnWindow()
        self.travel_ref = None
        if self.travel_reference and self.reward_version=="v2":
            from motion_reference import TravelReference
            self.travel_ref = TravelReference(self.hz)
        if self.reward_version=="v5":
            from rolling_reward import RollingReward
            if not self.robust or self.coordinated or self.turn_boost_v or not self.reward_only:
                raise ValueError("v5 requires measured reward-only training")
            self.tracking = RollingReward(self.hz,self.leg_arm,self.params.get("encoder_variant")=="F")
        if self.reward_version=="v4":
            from motion_reference import Tracking
            if not self.robust or self.coordinated or self.turn_boost_v:
                raise ValueError("v4 expects measured plant and unassisted policy")
            self.tracking = Tracking(self.hz,self.leg_arm)
        self.assist_fraction = options.get("assist_fraction",1.)
        self.coord = None
        if self.coordinated:
            from adaptive import Coordination
            self.coord = Coordination()
        self.hold = None
        if self.heading_enabled:
            from adaptive import HeadingHold
            self.hold = HeadingHold()
            self.ref_angle = 0.
            self.ref_xy = self.data.qpos[:2].copy()
        self.adaptive = None
        if self.params.get("adaptive"):
            from adaptive import Adaptive
            # Adaptive.load calls mj_setConst. Restore the original center first
            # because workers cache environments across many episodes.
            self.model.body_ipos[self.chassis] = self.nominal_ipos + options.get("chassis_offset",0.)
            self.adaptive = Adaptive(self,options)
        self.replay_sensors = self.robust and options.get("replay_sensors",True)
        self.fit_motor = self.robust and options.get("fit_motor",True)
        hardware = Hardware
        if settings.measured:
            from turn50_measured import MeasuredHardware
            hardware = MeasuredHardware
        self.hw = hardware(self,self.np_random,options) if self.robust else None
        if self.adaptive:
            self.adaptive.update(self)
        self.data.qpos[2] += self.geometry["wheel_radius_m"]*(1/math.cos(self.slope)-1)
        mujoco.mj_forward(self.model,self.data)
        return self._observe(),{}

    def _orientation(self):
        rotation = self.data.xmat[self.chassis].reshape(3,3)
        pitch = math.asin(np.clip(-rotation[2,0],-1.,1.))
        roll = math.atan2(rotation[2,1],rotation[2,2])
        return pitch,roll

    def _observe(self):
        gyro = self.data.sensor("body_gyro").data
        half_track = self.geometry["wheel_track_m"]/2
        if self.replay_sensors:
            gyro = self.hw.gyro
        speeds = self.hw.omega if self.replay_sensors else self.data.qvel[self.axles]
        if self.replay_sensors and self.hw.cascade:
            speeds = self.hw.policy_speed
        roll_target_est = (self.leg_height[0]-self.leg_height[1])/(2*half_track)
        values = np.r_[self.pitch_est,-gyro[1],self.roll_est,gyro[0],-gyro[2],
                       speeds[::-1],self.leg_height.mean()-.100,
                       roll_target_est,self.odom,self.command,self.previous]
        if self.adaptive:
            values[0] += self.adaptive.bias-self.adaptive.trim
            values[1] = self.pitch_rate
            values[2] += self.adaptive.roll_bias
        # Retain the true wheel integral for diagnostics. Only provide a
        # position error while holding a stationary reference.
        if self.parking_gain is not None:
            # Use only estimated wheel travel, never simulator world position.
            # Do not alter the actual command used for reward and station keeping.
            if not np.any(self.command[:2]):
                values[10] = np.clip(-self.parking_gain*self.odom,-.15,.15)
            values[9] = self.hold.error if self.hold and not self.command[1] else 0.
        elif self.park_odom and np.any(self.command[:2]):
            values[9] = 0.
        values[12] -= .100
        frame = np.clip(values/SCALE,-8,8).astype(np.float32)
        if not self.frames:
            self.frames.extend([frame]*self.history)
        else:
            self.frames[0] = frame
        return np.concatenate(self.frames)

    def _servo_target(self, applied):
        return np.concatenate([leg_angles(0,h,self.geometry)-self.zero_angles for h in self.leg_height])

    def _advance(self, action):
        a = self.actuation
        half_track = self.geometry["wheel_track_m"]/2
        if self.hw:
            applied = self.hw.advance(self,action)
            half_track = self.leg_arm
        else:
            self.delay_line.append(action)
            applied = self.delay_line.popleft()
        common = a["uq_max_v"]*applied[0]
        room = a["uq_max_v"]-abs(common)
        differential = np.clip(a["uq_max_v"]*applied[1],-room,room)
        volts = np.array([common+differential,common-differential])  # left, right
        if self.fit_motor:
            demand = self.hw.demand(volts,self.data.qvel[self.axles])
        else:
            demand = wheel_demand(volts,self.data.qvel[self.axles],a["wheel_torque_per_v_nm"],
                                  self.dead,a["wheel_rpm_per_v"],self.axle_damping,a["wheel_torque_limit_nm"])
        tau = self.hw.tau if self.fit_motor else a["wheel_torque_time_constant_s"]
        self.wheel_torque += self.dt/(self.dt+tau)*(demand-self.wheel_torque)
        self.data.ctrl[self.motor_ids] = self.wheel_torque
        low, high = self.height_bounds
        center = np.clip(H_MIN+(H_MAX-H_MIN)*(applied[2]+1)/2,low,high)
        offset = np.clip(half_track*np.sin(self.roll_limit*applied[3]),
                         -min(center-low,high-center),min(center-low,high-center))
        goal = center+np.array([offset,-offset])
        if self.hw:
            self.hw.leg_step(self,goal)
        else:
            self.leg_height += np.clip(goal-self.leg_height,-a["leg_speed_m_s"]*self.dt,
                                   a["leg_speed_m_s"]*self.dt)
        servo_target = self._servo_target(applied)
        previous = self.data.ctrl[self.servo_ids].copy()
        self.data.ctrl[self.servo_ids] = previous+np.clip(servo_target-previous,
                           -a["servo_speed_rad_s"]*self.dt,a["servo_speed_rad_s"]*self.dt)
        mujoco.mj_step(self.model,self.data)
        if not (self.replay_sensors and self.hw.encoder_filter):
            self.odom += self.dt*self.geometry["wheel_radius_m"]*self.data.qvel[self.axles].mean()
        # Approximate the firmware's gravity/gyro complementary filter. The
        # accelerometer measurement includes body acceleration during motion.
        gyro = self.data.sensor("body_gyro").data
        acceleration = self.data.sensor("body_accelerometer").data
        sample_dt = self.dt
        if self.replay_sensors:
            sample = self.hw.sample(self,gyro,acceleration)
            if sample is None:
                return
            gyro,acceleration,sample_dt = sample
        if hasattr(self,'fuse_sample'):
            self.fuse_sample(gyro,acceleration,sample_dt)
            return
        ax, ay, az = acceleration
        acc_pitch = math.atan2(ax,math.hypot(ay,az))
        acc_roll = math.atan2(ay,az)
        gravity_sq = 9.81**2
        if self.replay_sensors:
            acc_pitch -= self.hw.pitch_zero
            acc_roll -= self.hw.roll_zero
            gravity_sq = self.hw.gravity_sq
        if self.adaptive:
            norm = math.hypot(ay,az)
            self.pitch_rate = (ay*gyro[2]-az*gyro[1])/norm if norm>4.905 else -gyro[1]
            dynamic = abs(np.dot(acceleration,acceleration)/gravity_sq-1)>.12 or abs(acc_pitch-self.pitch_est)>.0873
            blend = sample_dt/((1.2 if dynamic else .35)+sample_dt)
            self.pitch_est += sample_dt*self.pitch_rate
            self.pitch_est += blend*(acc_pitch-self.pitch_est)
            self.roll_est = (1-blend)*(self.roll_est+sample_dt*gyro[0])+blend*acc_roll
            return
        tau = 1.2 if abs(np.dot(acceleration,acceleration)/gravity_sq-1)>.12 else .35
        blend = sample_dt/(tau+sample_dt)
        self.pitch_est = (1-blend)*(self.pitch_est-sample_dt*gyro[1])+blend*acc_pitch
        self.roll_est = (1-blend)*(self.roll_est+sample_dt*gyro[0])+blend*acc_roll

    def balance_angle(self):
        return equilibrium_pitch(self.data,self.chassis,self.wheel_bodies)

    def _physical_metrics(self):
        pitch,roll = self._orientation()
        velocity = np.zeros(6)
        # XBODY gives the hip frame. BODY rotates with the principal inertia axes.
        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_XBODY,self.chassis,velocity,1)
        centers = self.data.xpos[self.wheel_bodies]
        world_to_base = self.data.xmat[self.chassis].reshape(3,3).T
        height = -np.mean(((world_to_base@(centers-self.data.xpos[self.chassis]).T).T)[:,2])
        contact_wheels = set()
        body_hit = False
        for contact in self.data.contact:
            if contact.dist<=0 and self.chassis_colliders.intersection((contact.geom1,contact.geom2)):
                body_hit = True
            if contact.dist<=0 and self.terrain.intersection((contact.geom1,contact.geom2)):
                other = contact.geom2 if contact.geom1 in self.terrain else contact.geom1
                if other in self.wheel_ids:
                    contact_wheels.add(other)
                else:
                    body_hit = True
        slip = []
        for geom,body in zip(self.wheel_ids,self.wheel_bodies):
            if geom in contact_wheels:
                world = np.zeros(6)
                mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_GEOM,geom,world,0)
                normal = self.data.geom_xmat[self.floor].reshape(3,3)[:,2]
                velocity_at_contact = world[3:]+np.cross(world[:3],-normal*self.geometry["wheel_radius_m"])
                slip.append(np.linalg.norm(velocity_at_contact-normal*(normal@velocity_at_contact)))
        failed = body_hit or abs(pitch)>math.radians(self.pitch_limit_deg) or abs(roll)>math.radians(22)
        return pitch,roll,velocity,height,max(slip,default=0.),failed,len(contact_wheels)

    def step(self, action):
        action = np.asarray(action,dtype=float)
        if action.shape!=(4,) or not np.all(np.isfinite(action)):
            raise ValueError("expected four finite action values")
        action = action.clip(-1,1)
        self.frames.appendleft(self.frames[0])
        if self.age%(self.hz//50):
            action[2:] = self.previous[2:]
        applied = action
        if self.adaptive:
            applied = action.copy()
            extra = self.adaptive.boost
            if self.adaptive.drive_assist:
                extra += min(.85,max(-.85,.45*6.5*action[0]))
            applied[0] = np.clip(action[0]+extra/6.5,-1,1)
        if self.hold:
            old_odom = self.odom
            if not self.command[1]:
                applied[1] += self.hold.volts.value/6.5
        self.turn_extra = 0.
        if self.turn_boost_v and self.command[1]:
            from adaptive import turn_boost
            self.turn_extra = turn_boost()(self.turn_boost_v,*self.command[1:],*self.leg_height)
            applied[1] += self.turn_extra/6.5
        if self.coord:
            raw = applied.copy()
            self.coord.apply(self,applied)
            if self.assist_fraction<1:
                applied = raw+self.assist_fraction*(applied-raw)
        for _ in range(self.substeps):
            self._advance(applied)
        self.age += 1
        if self.adaptive:
            self.adaptive.update(self)
        pitch,roll,velocity,height,slip,failed,wheels = self._physical_metrics()
        v,yaw,h,lean = self.command
        if self.coord and v==0:
            yaw += .55*(yaw/1.2)*abs(yaw/1.2)
        standing = not np.any(self.command[:2]) if self.reward_version!="v1" else abs(v)<.01 and abs(yaw)<.05
        physical_rate = -(velocity[2]*math.cos(roll)+velocity[1]*math.sin(roll))/math.cos(pitch)
        v3 = self.reward_version=="v3"
        v5 = self.reward_version=="v5"
        v4 = self.reward_version in ("v4","v5")
        reference = self.command
        use_com = self.travel_ref is not None and self.travel_reference=="com"
        if self.travel_ref is not None:
            mat = self.data.xmat[self.chassis]
            heading = math.atan2(mat[3],mat[0])
            vx,vy = self.data.qvel[:2]
            speed = vx*math.cos(heading)+vy*math.sin(heading)
            reference,standing,drift,balance = self.travel_ref.advance(
                self.command,speed,self.data.qpos[:2])
            v = reference[0]
        if v4:
            # Project the world velocity of the hip midpoint onto the horizontal heading.
            mat = self.data.xmat[self.chassis]
            heading = math.atan2(mat[3],mat[0])
            vx,vy = self.data.qvel[:2]
            speed = vx*math.cos(heading)+vy*math.sin(heading)
            lateral = vy*math.cos(heading)-vx*math.sin(heading)
            if v5:
                limit = self.actuation["uq_max_v"]
                common = limit*applied[0]
                room = limit-abs(common)
                diff = max(-room,min(room,limit*applied[1]))
                low,high = self.height_bounds
                center = max(low,min(high,H_MIN+(H_MAX-H_MIN)*(applied[2]+1)/2))
                margin = min(center-low,high-center)
                off = max(-margin,min(margin,self.leg_arm*math.sin(self.roll_limit*applied[3])))
                centers = self.data.xpos[self.wheel_bodies]-self.data.xpos[self.chassis]
                lengths = -(centers@self.data.xmat[self.chassis].reshape(3,3)[:,2])
                score,terms,reference = self.tracking.score(
                    self.command,self.data.qpos[:2],heading,speed,physical_rate,roll,pitch,
                    velocity[1],velocity[0],lateral,slip,wheels,(common+diff,common-diff),
                    self.data.qvel[self.axles],lengths,(center+off,center-off),failed)
            else:
                score,terms,reference = self.tracking.score(
                    self.command,self.data.qpos[:2],speed,physical_rate,height,roll,pitch,velocity[1],
                    lateral,slip,wheels,float(self.hw.volts.mean()),failed)
        else:
            if self.travel_ref is None:
                speed = velocity[3]
                drift = np.linalg.norm(self.data.qpos[:2]-self.anchor)
            if v3:
                # Keep one yaw target for driving and pivoting. Penalize cumulative lag.
                extra = dict(turning=bool(yaw),deficit=self.window.update(yaw,physical_rate,self.hz),support=wheels)
            else:
                extra = dict(version=self.reward_version)
                if self.travel_ref is not None:
                    extra["travel_balance"] = balance
                    if use_com:
                        extra["equilibrium"] = self.balance_angle()
            score,terms = (performance_reward if v3 else motion_reward)(**extra,hz=self.hz,
                speed_error=speed-v,yaw_error=(physical_rate if v3 else -velocity[2])-yaw,height_error=height-h,
                roll_error=roll-lean,pitch=pitch,pitch_rate=velocity[1],lateral_speed=velocity[4],
                standing=standing,
                drift=drift,wheel_slip=slip,
                effort=np.mean(np.square(self.wheel_torque/self.actuation["wheel_torque_limit_nm"])),
                mechanical_power=np.sum(abs(self.data.actuator_force*self.data.actuator_velocity)),
                action_change=np.mean(np.square(action-self.previous)),failed=failed)
        if self.expanded and not (v3 or v4):
            # Bounded penalties for persistent tracking offsets, yaw and loss of support.
            costs = ((0. if use_com and not standing else .30*min(1.,abs(speed-v)/.17))
                     +.28*min(1.,abs(roll-lean)/.14)
                     +.22*min(1.,abs(-velocity[2]-yaw)/.38)
                     +.35*(wheels<2))
            if not failed:
                terms["tracking_margin"] = -min(.65*score,costs)
                score += terms["tracking_margin"]
        if self.hold:
            self.hold.update(self,self.odom-old_odom)
            m = self.data.xmat[self.chassis]
            angle = math.atan2(m[3],m[0])
            if yaw or (v4 and reference[1]):
                self.ref_angle = angle
                self.ref_xy = self.data.qpos[:2].copy()
            elif not failed and not v5:
                dx,dy = self.data.qpos[:2]-self.ref_xy
                cross = dy*math.cos(self.ref_angle)-dx*math.sin(self.ref_angle)
                err = math.remainder(angle-self.ref_angle,2*math.pi)
                rate = (velocity[2]*math.cos(roll)+velocity[1]*math.sin(roll))/math.cos(pitch)
                cost = heading_cost(err,cross,rate,standing)
                terms["heading"] = -max(0.,score)*cost/(2.5+cost)
                score += terms["heading"]
        if self.reward_only and not (v3 or v4) and not failed:
            from reward import tracking_reward
            rate = -(velocity[2]*math.cos(roll)+velocity[1]*math.sin(roll))/math.cos(pitch)
            extra = tracking_reward(v,yaw,h,lean,self.leg_arm,self.leg_height,rate,roll,speed)
            # Reward only. Keep the observed command and all actuator paths unchanged.
            terms["paired_tracking"] = .55*(extra-score)
            score += terms["paired_tracking"]
        if use_com and not standing and not failed:
            from reward import travel_speed_loss
            # Outside the credit normalization so large misses retain a slope.
            terms["speed_huber"] = -.20*travel_speed_loss(speed-v)
            score += terms["speed_huber"]
        if self.coord and not failed:
            # Penalize each leg separately and track ground-frame turn speed.
            delta = self.leg_arm*math.sin(lean)
            leg_error = np.mean(np.abs(self.leg_height - [h+delta,h-delta]))
            rate = -(velocity[2]*math.cos(roll)+velocity[1]*math.sin(roll))/math.cos(pitch)
            cost = .65*leg_error/(.005+leg_error)
            # Score raw policy geometry as well, so the mixer cannot mask errors.
            if not (v and yaw):
                mid = .110+.025*action[2]
                off = self.leg_arm*math.sin(self.roll_limit*action[3])
                excursion = abs(mid-h)+abs(off-delta)
                cost += .6*excursion/(.007+excursion)
            if yaw:
                cost += .95*abs(rate-yaw)/(.12+abs(rate-yaw))
                cost += .18*abs(self.coord.out[0])/2.9
            terms["coordination"] = -score*cost/(2.5+cost)
            score += terms["coordination"]
        self.previous = action
        if not v4 and self.travel_ref is None:
            mat = self.data.xmat[self.chassis]
            heading = math.atan2(mat[3],mat[0])
            vx,vy = self.data.qvel[:2]
            speed = vx*math.cos(heading)+vy*math.sin(heading)
        info = dict(terms=terms,reference=reference,ground_rate=physical_rate,yaw_goal=yaw,pitch_deg=math.degrees(pitch),roll_deg=math.degrees(roll),
                    height_m=height,body_speed_m_s=speed,wheel_contacts=wheels,slip_m_s=slip)
        if self.hw:
            info.update(uq_lr=self.hw.volts.copy(),torque_lr=self.wheel_torque.copy(),
                        force_xyz=self.data.xfrc_applied[self.chassis,:3].copy(),
                        imu_age_ms=(self.data.time*1e6-self.hw.last_us)/1000+3 if self.replay_sensors else 0.)
        if not failed and self.age%(3*self.hz)==0 and not self.fixed_command:
            was_neutral = not np.any(self.command[:2])
            self.command = self._command()
            if self.reward_version=="v1" or not was_neutral or np.any(self.command[:2]):
                self.anchor = self.data.qpos[:2].copy()
                self.odom = 0.
        return self._observe(),score,bool(failed),self.age>=self.hz*(60 if self.adaptive else 10),info
