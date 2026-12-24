"""Cold start on the full 106 fit2 plant; 104 teacher and validation protocol."""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import torch
from cold_104 import policy, REWARD
from train_104 import save, measure
from rollout_106 import FIT2, World, rollout

ROOT = Path(__file__).parent / "runs/106_cold_fit2"


def selection(best, stale, step, score):
    if not math.isfinite(score):
        raise FloatingPointError("invalid validation return")
    if best is None or score > best["score"]:
        return dict(step=step, score=score), 0, True
    return best, stale + 1, False


@torch.no_grad()
def hold106(weights, stop):
    torch.set_num_threads(1)
    torch.manual_seed(106302)
    from policy_100 import Policy
    net = Policy(width=weights["actor.0.bias"].numel()).eval()
    net.load_state_dict(weights)
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.100, 0],
            [0.0, 0.0, 0.123, 0],
            [0.3, 0.0, 0.123, 0],
            [-0.3, 0.0, 0.123, 0],
            [0.0, 1.0, 0.123, 0],
        ]
    )
    e = World(torch.full((len(cmd),), -0.042), FIT2)
    hold = cmd.clone()
    hold[:, :2] = 0
    log = []
    for i in range(400):
        if i % 20 == 0 and stop.exists():
            raise InterruptedError("STOP")
        a = net(e.observe(hold if i < 100 else cmd))
        if i % 4:
            a[:, 2:] = e.old[:, 2:]
        e.advance(a)
        if e.fall.any():
            return dict(
                complete=False, first_fall_tick=i + 1, fall_mask=e.fall.tolist()
            )
        if i >= 200:
            log.append(measure(e))
    y = torch.stack(log).double()
    w = torch.hann_window(200, periodic=False, dtype=y.dtype)[:, None]
    x = y[:, :, 5]
    f = torch.fft.rfft(w * (x - x.mean(0)), dim=0)
    power = 2 * f.abs().square() / (200 * w.square().sum())

    def band(lo, hi):
        return power[lo : hi + 1].sum(0).sqrt().rad2deg().tolist()

    return dict(
        complete=True,
        cases=["hold100", "hold123", "forward", "reverse", "spin"],
        pitch_dps_15_19=band(15, 19),
        pitch_dps_6_40=band(6, 40),
        speed_mae=(y[:, :, 0] - cmd[:, 0]).abs().mean(0).tolist(),
        yaw_mae=(y[:, :, 1] - cmd[:, 1]).abs().mean(0).tolist(),
    )


@torch.no_grad()
def evaluate(net, stop, batch, ticks, device, workers, streak):
    from validate_cold_104 import case, probe_seeds, assess, TRANSFER

    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    with ProcessPoolExecutor(workers) as pool:

        def submit(stage, s, m):
            return pool.submit(
                case, (weights, stage, s, m, stop), fixed_phase=FIT2.fixed_phase
            )

        diag = pool.submit(hold106, weights, stop)
        jobs = [submit(0, s, m) for s in probe_seeds(0, 600000) for m in (False, True)]
        short = rollout(net, 901037, batch, ticks, device, False, stop)
        rows = [f.result() for f in jobs]
        result = dict(assess(rows), rows=rows, short=short, hold106=diag.result())
        if not result["falls"] and streak >= 7:
            checks = [submit(4, s, m) for s, m in TRANSFER]
            result["transfer_checks"] = [f.result() for f in checks]
            result["transfer_passed"] = not any(
                r["fall"] for r in result["transfer_checks"]
            )
    return result


def train(
    root=ROOT,
    steps=150,
    seed=104069,
    batch=512,
    ticks=100,
    interval=5,
    patience=5,
    workers=4,
    device="cuda",
    resume=False,
):
    if min(steps, batch, ticks, interval, patience, workers) < 1:
        raise ValueError("positive settings required")
    stop = root / "STOP"
    if stop.exists():
        print("STOP present; paused", flush=True)
        return
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = policy().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.0015)
    config = dict(
        version="106_cold_fit2_v1",
        plant=asdict(FIT2),
        reward=REWARD,
        seed=seed,
        lr=0.0015,
        clip=1.0,
        device=device,
        batch=batch,
        ticks=ticks,
        interval=interval,
        patience=patience,
        steps=steps,
        selection="104_muJoCo_validation_return",
        width=net.actor[0].out_features,
    )
    best = None
    stale = streak = start = 0

    def state(step):
        return dict(
            step=step,
            config=config,
            stale=stale,
            best=best,
            streak=streak,
            model=net.state_dict(),
            opt=opt.state_dict(),
        )

    if resume:
        ck = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
        previous = ck["config"]
        if steps < previous["steps"] or dict(previous, steps=steps) != config:
            raise ValueError("incompatible 106 recipe")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"] + 1
        best, stale, streak = ck["best"], ck["stale"], ck["streak"]
        if stale >= patience or start > steps:
            print("Run already finished", best, flush=True)
            return
        if steps > previous["steps"]:
            print("Extending run", previous["steps"], "->", steps, flush=True)
            save(root / "latest.pt", state(ck["step"]))
            (root / "recipe.json").write_text(json.dumps(config, indent=2))
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "recipe.json").write_text(json.dumps(config, indent=2))
        save(root / "latest.pt", state(-1))
    print(root, config, flush=True)
    for step in range(start, steps + 1):
        if stop.exists():
            break
        print("106", step, "/", steps, flush=True)
        began = time.monotonic()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        row = dict(step=step)
        try:
            if step:
                opt.zero_grad(set_to_none=True)
                row.update(rollout(net, seed + step, batch, ticks, device, True, stop))
                row["grad"] = float(
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                )
                opt.step()
            if step % interval == 0 or step == steps:
                print("Validating 106 and MuJoCo", flush=True)
                report = evaluate(net, stop, batch, ticks, device, workers, streak)
                score = report["validation_return"]
                best, stale, improved = selection(best, stale, step, score)
                streak = streak + 1 if step and not report["falls"] else 0
                row.update(
                    validation_return=score,
                    val_falls=report["falls"],
                    improved=improved,
                    short=report["short"],
                    hold106=report["hold106"],
                    transfer_passed=report.get("transfer_passed"),
                )
                (root / f"validation{step:03}.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False)
                )
            if stop.exists():
                raise InterruptedError("STOP")
        except (InterruptedError, KeyboardInterrupt):
            print("Paused before commit. Resume from latest.pt.", flush=True)
            return
        row.update(
            stale=stale,
            best=best,
            streak=streak,
            seconds=round(time.monotonic() - began, 2),
        )
        if device.startswith("cuda"):
            row["peak_allocated_MiB"] = round(
                torch.cuda.max_memory_allocated(device) / 2**20
            )
        line = json.dumps(row, allow_nan=False)
        data = state(step)
        if "validation_return" in row:
            save(root / f"step{step:03}.pt", data)
            if improved:
                save(root / "best.pt", data)
            if row["transfer_passed"] and not (root / "cold.pt").exists():
                save(root / "cold.pt", data)
        save(root / "latest.pt", data)
        with (root / "training.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)
        if stale >= patience:
            print(
                "Early stop after",
                stale,
                "evaluations without improvement. Best",
                best,
                flush=True,
            )
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    for name, default in dict(
        steps=150, seed=104069, batch=512, ticks=100, interval=5, patience=5, workers=4
    ).items():
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))

