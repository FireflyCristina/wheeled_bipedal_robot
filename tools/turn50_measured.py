"""COM7 session 3 timing for the lubricated turn-018 experiment."""
import csv
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from hardware_profile import Hardware


def extract(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    def column(key):
        return np.array([int(row[key]) for row in rows], dtype=np.int64)
    stamp = column("stamp")
    if not np.all(column("session") == 3) or not np.all(np.diff(column("frame")) == 1):
        raise ValueError(f"Non-contiguous trace: {path}")
    timing = [np.diff(stamp) % 2**32]
    for side in "lr":
        if not np.array_equal(column("sample_"+side)[1:], stamp[:-1]):
            raise ValueError(f"Unmatched {side} feedback: {path}")
        timing.append((column("applied_"+side)[1:]-stamp[:-1]) % 2**32 + column("read_us")[:-1])
    result = np.stack(timing)
    if not np.all((result > 0) & (result < 10000)):
        raise ValueError(f"Invalid timing: {path}")
    return result


@lru_cache(maxsize=1)
def traces():
    return np.load(Path(__file__).with_name("timing.npy"), allow_pickle=False)


class MeasuredHardware(Hardware):
    def __init__(self, env, rng, options):
        super().__init__(env, rng, options)
        if not self.ride_clock or not env.fit_motor:
            raise ValueError("Measured profile requires 200 Hz adaptive motor simulation")
        # Timing replay must not change the mechanical model.
        if np.any(env.model.dof_frictionloss[env.axles]):
            raise ValueError("Net bench fit expects zero additional axle frictionloss")
        bank = traces()
        # Reuse the randomized phase without changing the motor/IMU draws.
        phase = self.index * len(bank) / len(self.trace)
        self.trace, self.left, self.right = bank[int(phase)]
        self.index = int((phase % 1) * len(self.trace))
        self.cursor = self.index
        self.queues = (deque(), deque())
        self.held = np.zeros(2)

    def advance(self, env, action):
        # Queue each motor from the original command. The base delay only drives
        # the legs. Applying that delay again to the wheel voltages would double it.
        if self.ticks % env.substeps == 0:
            cap = self.a["uq_max_v"]
            common = cap * action[0]
            room = cap - abs(common)
            diff = min(room, max(-room, cap * action[1]))
            i = self.cursor
            self.queues[0].append((env.data.time + self.left[i]*1e-6, common + diff))
            self.queues[1].append((env.data.time + self.right[i]*1e-6, common - diff))
            self.cursor = (i+1) % len(self.trace)
        for side, q in enumerate(self.queues):
            while q and q[0][0] <= env.data.time + 1e-10:
                _, self.held[side] = q.popleft()
        return super().advance(env, action)

    def demand(self, volts, speed):
        return super().demand(self.held, speed)
