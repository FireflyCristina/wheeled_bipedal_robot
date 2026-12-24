"""Differentiable 106 training intervals. Only observation sampling uses randomness."""

from collections import deque
from types import SimpleNamespace
from functools import partial
import copy
from torch.utils.checkpoint import checkpoint
from cold_104 import DRIVE, rollout as base_rollout
from dynamics_101 import State
from env_106 import Config, World
from tire_102 import Memory

# Same fixed-phase fit2 candidate as the continuous vibration reproduction.
FIT2 = Config(
    imu_ms=2,
    encoder_ms=1,
    command_ms=2,
    motor_ms=0.9,
    shear_ratio=0.32,
    friction_share=1.0,
    gain=0.9,
)


def advance(e, action, wrench=None):
    """Checkpoint a whole 5 ms interval, including the delay lines on its boundary."""
    base = copy.copy(e)
    base.drive = copy.copy(e.drive)
    base.s = base.mem = base.delayed = base.old = base.hist = base.sensors = None
    for key in (*DRIVE, "pending", "targets"):
        setattr(base.drive, key, None)
    end = 7 + len(DRIVE)
    size = e.sensors.buffer.maxlen
    nt = len(e.drive.targets)

    def interval(a, force, *state):
        w = copy.copy(base)
        w.drive = copy.copy(base.drive)
        w.s = State(*state[:5])
        w.mem = Memory(*state[5:7])
        for key, value in zip(DRIVE, state[7:end]):
            setattr(w.drive, key, value)
        w.drive.targets = deque(state[end:])
        # Samples are only read outside this interval. Return the newly captured
        # 1 ms states and let the outer ring retain any older samples it needs.
        recent = deque(maxlen=size)
        w.sensors = SimpleNamespace(capture=recent.append)
        w.advance(a, force)
        return (
            *w.s,
            *w.mem,
            *(getattr(w.drive, k) for k in DRIVE),
            *(v.clone() for v in w.drive.targets),
            *(v.clone() for sample in recent for v in sample),
            w.fall,
            w.air,
        )

    out = checkpoint(
        interval,
        action,
        wrench,
        *e.s,
        *e.mem,
        *(getattr(e.drive, k) for k in DRIVE),
        *e.drive.targets,
        use_reentrant=True,
        preserve_rng_state=False,
    )
    e.s = State(*out[:5])
    e.mem = Memory(*out[5:7])
    for k, v in zip(DRIVE, out[7:end]):
        setattr(e.drive, k, v)
    e.drive.targets = deque(out[end : end + nt])
    for i in range(end + nt, len(out) - 2, 5):
        e.sensors.capture(State(*out[i : i + 5]))
    e.delayed = e.sensors.buffer[-1]
    e.fall, e.air = out[-2:]
    e.drive.tick += 5
    e.old = action


def rollout(
    net, seed, b, ticks, device, training, stop=None, recompute=True, plant=FIT2
):
    return base_rollout(
        net,
        seed,
        b,
        ticks,
        device,
        training,
        stop,
        recompute,
        world_factory=partial(World, config=plant),
        advance_fn=advance,
    )
