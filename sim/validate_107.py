"""Matched 107 selection and diagnostics."""

import math
import torch
import numpy as np
from env_107 import HEIGHTS, GAINS, CASES, trials, rollout


def score(costs, live):
    # A fall loses the entire remaining return, including the failure tick.
    returns = (live / (1 + costs)).mean(0)
    tail = returns.sort().values[: math.ceil(0.2 * len(returns))].mean()
    return returns, 0.7 * returns.mean() + 0.3 * tail, tail


def mean(x, mask):
    selected = x[mask]
    return float(selected.mean()) if selected.size else None


@torch.no_grad()
def validate(net, device, stop, weight, out=None, ticks=600):
    t = trials(901107, 756, device, True)
    info, cost, live, power, metrics = rollout(
        net, t, ticks, False, stop, weight=weight
    )
    returns, overall, tail = score(cost, live)
    if out:
        np.savez_compressed(
            out,
            index=t.index.cpu().numpy(),
            height=t.h.cpu().numpy(),
            gain=t.gains.cpu().numpy(),
            returns=returns.cpu().numpy(),
            live=live.cpu().numpy(),
            power=power.cpu().numpy(),
            metrics=metrics.cpu().numpy(),
            push_end=t.end.cpu().numpy(),
            force=t.pulse[:, 0, 0].cpu().numpy(),
        )
    r = returns.cpu().numpy()
    height, gain, side, case = t.index.cpu().numpy().T
    valid = live.cpu().numpy()
    fell = ~valid[-1]
    v, w, d, u, y = metrics.cpu().numpy().transpose(2, 0, 1)
    vib = power.cpu().numpy()
    time = np.arange(ticks)[:, None]
    quiet = valid & (time >= min(60, ticks // 2))
    rms = np.degrees(np.sqrt((vib * quiet).sum(0) / quiet.sum(0).clip(1)))
    # Time to first uninterrupted 100 ms within both speed bands.
    end = t.end.cpu().numpy()
    ok = valid & (time >= end) & (np.abs(v) < 0.06) & (np.abs(w) < 0.18)
    recovered = np.full(len(r), np.nan)
    if ticks >= 20:
        stable = np.lib.stride_tricks.sliding_window_view(ok, 20, axis=0).all(-1)
        recovered = np.where(stable.any(0), (stable.argmax(0) - end) * 5, np.nan)

    def group(mask):
        held = mask & (case == 0) & ~fell
        push = mask & (case == 1)
        stopped = mask & np.isin(case, [2, 3]) & ~fell
        return dict(
            n=int(mask.sum()),
            falls=int(fell[mask].sum()),
            score=float(r[mask].mean()),
            stand_rms_dps=mean(rms, held),
            stand_p90_dps=float(np.percentile(rms[held], 90)) if held.any() else None,
            speed_mae=mean(np.abs(v - u), valid & mask & (u != 0)),
            yaw_mae=mean(np.abs(w - y), valid & mask & (y != 0)),
            recovery_ms=mean(recovered, push & np.isfinite(recovered) & ~fell),
            unrecovered=int((push & (~np.isfinite(recovered) | fell)).sum()),
            stop_mm=mean(d[-1] * 1000, stopped) if ticks > 320 else None,
        )

    matrix = r.reshape(6, 7, 3, 6).mean((2, 3))
    worst = np.unravel_index(matrix.argmin(), matrix.shape)
    tracking = ((v - u) / 0.23) ** 2 + ((w - y) / 0.65) ** 2
    moving = case >= 2
    info.update(
        validation_return=float(overall),
        average=float(r.mean()),
        tail=float(tail),
        stability=float((valid[:, case == 0] / (1 + vib[:, case == 0])).mean()),
        tracking=float((valid[:, moving] / (1 + tracking[:, moving])).mean()),
        all=group(height >= 0),
        by_height={h: group(height == i) for i, h in enumerate(HEIGHTS)},
        by_case={name: group(case == i) for i, name in enumerate(CASES)},
        height_gain=matrix.tolist(),
        worst=[HEIGHTS[worst[0]], GAINS[worst[1]]],
        launch={
            ms: mean(np.sign(u[i]) * v[i], valid[i] & np.isin(case, [2, 3]))
            for ms in (200, 500, 1000)
            if (i := 39 + ms // 5) < ticks
        },
    )
    return info
