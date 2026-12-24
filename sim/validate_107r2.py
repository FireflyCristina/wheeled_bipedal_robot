"""Run the actual C++ D8 controller and assists against the 107 plant on Windows."""

import ctypes
from pathlib import Path
import subprocess
import numpy as np
import torch
from env_107 import World, PLANT, mechanical_trim, measure
from env_103 import angles
from scene_103 import external

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sim/results/107r2"


@torch.no_grad()
def run():
    dll = ROOT / ".pio/assist107r2.dll"
    dll.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++11",
            "-DMODEL_106",
            "-DFIXED_PHASE_104",
            "-DMODEL_107",
            "-Isrc",
            "-Itest/host",
            "-shared",
            "-static",
            "test/host/assist107r2.cpp",
            "-o",
            str(dll),
        ],
        cwd=ROOT,
        check=True,
    )
    fn = ctypes.CDLL(str(dll)).tickR2
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    torch.manual_seed(10791)
    torch.set_num_threads(1)
    device = "cuda"
    grid = torch.cartesian_prod(
        *[
            torch.tensor(x, device=device, dtype=torch.float)
            for x in (
                [0, 1, 2, 3],
                [0.085, 0.105, 0.135],
                [0.85, 1.0, 1.2, 1.3],
                [-1.5, 0, 1.5],
                [0, 1, -1, 2, 3, 4, 5, 6, 7],
            )
        ]
    )
    mode, h, g, bias, task = grid.T
    yawbias = bias.roll(9)
    z = h * 0
    ref = World(z, PLANT, initial_height=h)
    e = World(
        mechanical_trim(ref.m, ref.s),
        PLANT,
        initial_height=h,
        gain=g[:, None].expand(-1, 2),
        bias=bias.deg2rad(),
    )
    e.sensors.noise = lambda x: torch.randn_like(x[: len(x) // 4]).repeat(4, 1)
    pulse = torch.stack(
        (
            2.0 * (task == 3) - 2.8 * (task == 6) + 2.8 * (task == 7),
            z,
            z,
            z,
            z,
            z + 0.02,
        ),
        1,
    )[:, None]
    initial = e.s
    trace = []
    for i in range(1760):
        # 5 seconds of standing then straight, spin, push, reverse or repeated braking.
        u = z
        w = z
        if 1000 <= i < 1500:
            u = torch.where(task.abs() == 1, task * 0.5, z)
            u = torch.where(task == 4, 0.5 if i < 1380 else -0.5, u)
            u = torch.where(task == 5, 0.5 if i < 1140 or 1230 <= i < 1370 else 0.0, u)
            w = (task == 2) * 1.2
        e.sensors.current = e.s
        p, r, gyro, wheel = e.sensors.sample(e.delayed)
        gx, gy, gz = gyro.T
        x = (
            torch.stack(
                (
                    p,
                    r,
                    gx,
                    gy,
                    gz + yawbias.deg2rad(),
                    *wheel.T,
                    u,
                    w,
                    h,
                    *e.drive.h.T,
                    mode,
                    (e.sensors.acc / 9.81).square().sum(1),
                ),
                1,
            )
            .cpu()
            .numpy()
        )
        y = np.empty((len(grid), 11), np.float32)
        if not fn(i, len(x), x.ctypes.data, y.ctypes.data):
            raise RuntimeError(i)
        a = torch.from_numpy(y).to(device)
        e.advance(a[:, :6], external(e.s, pulse) if 1100 <= i < 1116 else None)
        trace.append(
            torch.stack(
                (
                    measure(e)[:, 0],
                    angles(e.s)[:, 2],
                    e.s.velocity[:, 4],
                    e.fall.float(),
                    *a[:, 6:].T,
                    e.s.velocity[:, 5],
                    a[:, 0],
                    angles(e.s)[:, 0],
                ),
                1,
            )
        )
        if e.fall.any():
            e.s = type(initial)(
                *(
                    torch.where(e.fall.view(-1, *([1] * (x.ndim - 1))), x0, x)
                    for x0, x in zip(initial, e.s)
                )
            )
            e.mem = e.mem.reset(e.fall)
        if i % 200 == 199:
            print(i, int(e.fall.sum()), flush=True)
    data = torch.stack(trace).cpu().numpy()
    assert np.isfinite(data).all()
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(
        OUT / "trials.npz",
        grid=grid.cpu().numpy(),
        trace=data,
        yaw=yawbias.cpu().numpy(),
    )


if __name__ == "__main__":
    run()

