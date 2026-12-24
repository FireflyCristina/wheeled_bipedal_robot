"""106 diagnostic plant. SI except explicitly labelled millisecond delays."""

from collections import deque
from dataclasses import dataclass
import math
import torch
from env_103 import World as BaseWorld
from dynamics_101 import Dynamics
from drive_101 import Drive
from scene_103 import Sensors
from tire_102 import Tire, Material
from mujoco_model import load_parameters


@dataclass(frozen=True)
class Config:
    hub: float = 0.0265
    radius: float = 0.033
    footprint: float = 0.020
    tread_mass_fraction: float = 0.22
    hardening: float = 2.0
    shear_ratio: float = 0.32
    shear_damping_s: float = 0.006
    motor_ms: float = 2.0
    gain: float = 1.0
    friction_share: float = 0.5
    friction_speed: float = 1.0
    mechanical_friction: bool = True
    command_ms: int = 2
    servo_extra_ms: int = 6
    imu_ms: int = 3
    encoder_ms: int = 1
    fixed_phase: bool = True
    rings: int = 96
    columns: int = 5

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("nonfinite parameter")
        if not (
            0 < self.hub < self.radius
            and 0 < self.footprint < 2 * self.radius
            and 0 < self.tread_mass_fraction < 1
            and self.hardening >= 0
            and self.gain > 0
            and self.motor_ms > 0
            and self.friction_speed > 0
            and 0 <= self.friction_share <= 1
        ):
            raise ValueError("invalid plant")
        if (
            not all(
                type(v) is int and v >= 0
                for v in (
                    self.command_ms,
                    self.servo_extra_ms,
                    self.imu_ms,
                    self.encoder_ms,
                    self.rings,
                    self.columns,
                )
            )
            or self.command_ms >= 5
        ):
            raise ValueError("invalid delay or quadrature")
        if math.sqrt(self.radius**2 - (self.footprint / 2) ** 2) <= self.hub:
            raise ValueError("static contact reaches hub")


class Tread(Tire):
    def __init__(self, m, c):
        self.thickness = c.radius - c.hub
        self.hardening = c.hardening
        mat = Material(
            length=c.footprint,
            load=float(m.masses.sum()) * 9.81 / 2,
            shear_ratio=c.shear_ratio,
            shear_damping_s=c.shear_damping_s,
        )
        super().__init__(m, c.rings, c.columns, mat)
        # Calibrate the nonlinear pressure integral at the measured static footprint.
        half = math.asin(c.footprint / (2 * c.radius))
        n = 1024
        integral = 0.0
        for i in range(n):
            depth = c.radius * (math.cos(half * (i + 0.5) / n) - math.cos(half))
            integral += depth * (1 + c.hardening * (depth / self.thickness) ** 2)
        self.modulus = mat.load / (
            2 * half * c.radius * m.g["wheel_width_m"] * integral / n
        )

    def elastic_depth(self, depth):
        # Progressive compression and a finite penalty for bottoming out on the rigid hub.
        return (
            depth * (1 + self.hardening * (depth / self.thickness).square())
            + 30 * (depth - self.thickness).relu()
        )


class Motor(Drive):
    def __init__(self, m, s, c, gain):
        super().__init__(m, s, gain_scale=gain)
        self.delay = c.command_ms
        self.gain = self.gain * c.gain
        self.a["wheel_torque_time_constant_s"] = 0.001 * c.motor_ms
        self.share = c.friction_share
        self.mechanical_friction = c.mechanical_friction
        self.scale_speed = c.friction_speed
        self.targets = deque([s.hip] * c.servo_extra_ms)

    def servo_target(self):
        self.targets.append(self.target)
        return self.targets.popleft()

    def demand(self, speed):
        # Split identified offsets between voltage dead zone and velocity-opposing friction.
        # Both endpoints have the same steady torque at high voltage/speed.
        a = self.a
        d = torch.where(self.volts >= 0, self.offset[..., 0], self.offset[..., 1])
        half = d.clamp(max=0.5)
        delta = self.volts.abs() - d
        dead = torch.where(
            delta >= half, delta, (delta + half).relu().square() / (4 * half)
        )
        effort = (1 - self.share) * self.volts.sign() * dead + self.share * self.volts
        if not self.mechanical_friction:
            effort = effort - self.friction(speed)
        drag = (
            self.gain * (30 / math.pi) / a["wheel_rpm_per_v"] - self.model.drag[-2:]
        ).relu()
        cap = a["wheel_torque_limit_nm"]
        return (self.gain * effort - drag * speed).clamp(-cap, cap)

    def friction(self, speed):
        slide = torch.where(speed >= 0, self.offset[..., 0], self.offset[..., 1])
        return self.share * slide * torch.tanh(speed / self.scale_speed)

    def step(self, state, action=None):
        tau = super().step(state, action)
        if not self.mechanical_friction:
            return tau
        # Bearing friction acts at the axle and is not filtered with motor current.
        loss = self.gain * self.friction(state.velocity[:, 10:])
        return torch.cat((tau[:, :4], tau[:, 4:] - loss), 1)

    def detach(self):
        super().detach()
        self.targets = deque(x.detach() for x in self.targets)


class Readout(Sensors):
    def __init__(self, s, bias, c):
        super().__init__(s, load_parameters()["imu"], bias)
        self.imu_ms = c.imu_ms
        self.encoder_ms = c.encoder_ms
        self.buffer = deque(maxlen=max(c.imu_ms, c.encoder_ms, 1))
        self.current = s
        self.buffer.extend([s] * self.buffer.maxlen)
        self.wheel = s.velocity[:, 10:].clone()

    def capture(self, state):
        self.buffer.append(state)

    def sample(self, unused):
        def at(ms):
            if not ms:
                return self.current
            return self.buffer[-min(ms, len(self.buffer))]

        # Absolute sample age, replacing the original one-ms delayed state.
        return super().sample(at(self.imu_ms)._replace(axle=at(self.encoder_ms).axle))


class World(BaseWorld):
    def plant(self, pitch):
        c = self.config
        params = load_parameters()
        params["geometry"]["wheel_radius_m"] = c.radius
        m = Dynamics(params)
        # Uniform hub disk and annular tread, co-rotating. Keep measured combined mass.
        r2 = c.hub**2 + c.tread_mass_fraction * c.radius**2
        ir = (3 * r2 + m.g["wheel_width_m"] ** 2) / 12
        m.wheel_I = torch.diag(m.eye.new_tensor([ir, r2 / 2, ir]))
        m = m.to(pitch)
        return m, Tread(m, c)

    def __init__(self, pitch, config=Config(), **kwargs):
        self.config = config
        super().__init__(pitch, **kwargs)
        self.drive = Motor(self.m, self.s, config, kwargs.get("gain"))
        self.sensors = Readout(self.s, self.bias, config)
        self.fixed_phase = config.fixed_phase
        # Match the installed firmware independently of the physical tire radius.
        self.odometry_radius = 0.02987055406

    def observe(self, cmd):
        self.sensors.current = self.s
        return super().observe(cmd)
