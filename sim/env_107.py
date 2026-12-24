"""107 paired motor and pose trials. SI units, 200 Hz policy."""

from dataclasses import replace
from types import SimpleNamespace
import torch
from rollout_106 import World, FIT2, advance
from pitch_104 import mechanical_trim, schedule
from cold_104 import terms
from train_104 import measure
from scene_103 import external
from dynamics_101 import State

HEIGHTS = [85, 95, 105, 115, 125, 135]
GAINS = [0.70, 0.85, 0.95, 1.0, 1.10, 1.20, 1.30]
CASES = ["stand", "push", "forward", "backward", "spin", "mixed"]
PLANT = replace(FIT2, gain=1.0)
WEIGHT = 0.65


def trials(seed, b, device, validation=False):
    torch.manual_seed(seed)

    def rand():
        return torch.rand(b, device=device)

    def signed():
        return rand() * 2 - 1

    def strata(weights):
        points = (torch.randperm(b, device=device) + rand()) / b
        return torch.bucketize(points, points.new_tensor(weights).cumsum(0)[:-1])

    def bins(weights, edges):
        i = strata(weights)
        edges = torch.tensor(edges, device=device, dtype=torch.float)
        return edges[i] + rand() * (edges[i + 1] - edges[i])

    if validation:
        index = torch.cartesian_prod(
            *(torch.arange(n, device=device) for n in (6, 7, 3, 6))
        )
        if b != len(index):
            raise ValueError("use all 756 paired validation cases")
        hi, gi, side, task = index.T
        h = (torch.tensor(HEIGHTS, device=device)[hi] + 2 * signed()).clamp(
            85, 135
        ) * 0.001
        g = torch.tensor(GAINS, device=device)[gi] + 0.018 * signed()
        diff = g.new_tensor([0.0, 1.0, -1.0])[side] * (0.035 + 0.015 * rand())
        gains = g[:, None] * torch.stack((1 + diff, 1 - diff), 1)
        u = torch.where(
            task == 2,
            0.45,
            torch.where(task == 3, -0.45, torch.where(task == 5, 0.35, 0.0)),
        )
        w = (
            torch.where(task == 4, 1.6, torch.where(task == 5, 1.0, 0.0))
            * signed().sign()
        )
        onset = 40
        change = 320
        force = (1.5 + rand()) * signed().sign() * (task == 1)
        start = (100 + 40 * rand()).long()
        duration = start * 0 + 16
        target = h
        lean = h * 0
        scale = 0.08
    else:
        index = None
        h = bins([0.30, 0.25, 0.15, 0.15, 0.15], HEIGHTS) * 0.001
        g = bins([0.15, 0.2, 0.3, 0.25, 0.1], [0.65, 0.85, 0.95, 1.10, 1.25, 1.35])
        gains = g[:, None] * (1 + 0.05 * torch.stack((signed(), signed()), 1))
        task = strata([0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.05])
        u = (
            (0.1 + 0.4 * rand())
            * signed().sign()
            * ((task == 2) | (task == 4) | (task == 5))
        )
        w = (0.3 + 1.5 * rand()) * signed().sign() * ((task == 3) | (task == 4))
        onset = 0
        change = 68
        force = (0.6 + 2.1 * rand()) * signed().sign() * (task == 1)
        start = (20 + 50 * rand()).long()
        duration = (10 + 10 * rand()).long()
        pose = strata([0.60, 0.20, 0.15, 0.05])
        pose = torch.where(task == 6, 3, torch.where(pose == 3, 0, pose))
        target = torch.where(
            pose == 1,
            h + 0.01 * signed(),
            torch.where(pose == 2, torch.where(h < 0.11, 0.135, 0.085), h),
        )
        lean = 0.2 * signed() * (pose == 3)
        room = 0.0825 * lean.sin().abs()
        target = target.clamp(0.085 + room, 0.135 - room)
        scale = torch.where(rand() < 0.55, 0.06, 1.0)
    z = h * 0
    bias = 0.015 * signed()
    e = World(z, PLANT, initial_height=h, gain=gains, bias=bias)
    pitch = mechanical_trim(e.m, e.s) + 0.065 * signed() * scale
    speed = 0.16 * signed() * scale
    yaw = 0.42 * signed() * scale
    e = World(
        pitch,
        PLANT,
        initial_height=h,
        gain=gains,
        bias=bias,
        speed=speed,
        rate=0.42 * signed() * scale,
    )
    e.s.velocity[:, 5] = yaw
    wheel = (speed[:, None] - e.m.arm * yaw[:, None] * e.m.direction) / (
        e.t.radius - e.t.sag
    )
    e.s.velocity[:, 10:] = wheel
    e.sensors.v = e.sensors.local_speed(e.s)
    e.sensors.wheel = wheel.clone()
    # Reconstruct the previous sampled encoder so the first velocity is not attenuated.
    e.sensors.encoder = e.s.axle - 0.005 * wheel

    def cmd(v, r):
        return torch.stack((v, r, target, lean), 1)

    if validation:
        segments = {
            0: cmd(z, z),
            onset: cmd(u, w),
            change: cmd(torch.where(task == 5, -u, z), z),
            460: cmd(z, z),
        }
    else:
        reverse = rand() < 0.5
        segments = {
            0: cmd(u, w),
            change: cmd(torch.where(task == 5, torch.where(reverse, -u, z), u), w),
        }
    pulse = torch.stack((force, z, z, z, z, z + 0.02), 1)[:, None]
    return SimpleNamespace(
        e=e,
        h=h,
        gains=gains,
        index=index,
        segments=segments,
        pulse=pulse,
        start=start,
        end=start + duration,
        task=task,
    )


def bandpass(rates):
    # Mirror at both boundaries to avoid a fictitious jump between end and start.
    n = len(rates)
    x = torch.cat((rates, rates.flip(0)), 0)
    f = torch.fft.rfftfreq(2 * n, 0.005, device=x.device)
    spectrum = torch.fft.rfft(x, dim=0)
    return torch.fft.irfft(
        spectrum * ((f >= 8) & (f <= 35))[:, None, None], n=2 * n, dim=0
    )[:n]


def rollout(net, t, ticks, training, stop=None, recompute=True, weight=WEIGHT):
    e = t.e
    initial = e.s
    anchor = e.s.xyz[:, :2]
    old = e.prev
    until = t.h * 0
    values, rates, weights, alive, metrics = [], [], [], [], []
    for i in range(ticks):
        if i % 10 == 0 and stop is not None and stop.exists():
            raise InterruptedError
        if i in t.segments:
            cmd = t.segments[i]
            changed = (cmd[:, :2] != old[:, :2]).any(1)
            release = (cmd[:, 0] == 0) & (old[:, 0] != 0)
            anchor = torch.where(release[:, None], e.s.xyz[:, :2], anchor)
            v, w = measure(e).detach()[:, :2].T
            until = torch.where(
                changed | (i == 0), schedule(v, w, cmd) + i * 0.005, until
            )
            old = cmd
            parked = (cmd[:, :2] == 0).all(1)
        active = ~e.fall
        a = net(e.observe(cmd))
        if i % 4 == 0:
            held = a[:, 2:4]
        a = torch.cat((a[:, :2], held, torch.zeros_like(a[:, 4:])), 1)
        hit = (i >= t.start) & (i < t.end)
        wrench = external(e.s, t.pulse * hit[:, None, None]) if i < 160 else None
        if training and recompute:
            advance(e, a, wrench)
        else:
            e.advance(a, wrench)
        dist = (e.s.xyz[:, :2] - anchor).norm(dim=1)
        cost = terms(e, cmd, a, dist, parked, until)
        values.append(torch.where(active[:, None], cost, 0.0))
        alive.append(~e.fall)
        omega = e.s.velocity[:, 3:6]
        rates.append(torch.where(active[:, None], omega, rates[-1] if rates else 0.0))
        weights.append(
            torch.where(
                hit & (t.task == 1),
                0.15,
                torch.where(i * 0.005 < until, 0.25, torch.where(parked, 1.0, 0.8)),
            )
        )
        if not training:
            metrics.append(
                torch.stack(
                    (measure(e)[:, 0], omega[:, 2], dist, cmd[:, 0], cmd[:, 1]), 1
                ).detach()
            )
        if e.fall.any():
            e.s = State(
                *(
                    torch.where(e.fall.view(-1, *([1] * (x.ndim - 1))), x0, x)
                    for x0, x in zip(initial, e.s)
                )
            )
            e.mem = e.mem.reset(e.fall)
    live = torch.stack(alive)
    vib = bandpass(torch.stack(rates))
    power = (vib.square() * vib.new_tensor([0.4, 1.0, 0.4])).sum(2)
    penalty = power * torch.stack(weights) * live
    base = torch.stack(values)
    costs = base.sum(2) + weight * penalty + 20 * (~live).float()
    loss = costs.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("107 nonfinite loss")
    info = dict(
        loss=loss.item(),
        falls=int(e.fall.sum()),
        terms=base.detach().mean((0, 1)).tolist(),
        vibration=float(weight * penalty.detach().mean()),
    )
    if training:
        loss.backward()
        return info
    return info, costs.detach(), live, power.detach(), torch.stack(metrics)
