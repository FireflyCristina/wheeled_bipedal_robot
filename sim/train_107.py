"""107 fine-tuning. Each committed step has a matched evaluation."""

import argparse
from pathlib import Path
import hashlib
import time
import json
import torch
from train_104 import save
from policy_100 import Policy
from env_107 import trials, rollout, GAINS, HEIGHTS, WEIGHT
from validate_107 import validate

RUNS = Path(__file__).resolve().parent / "runs"
ROOT = RUNS / "107_gain_height"
SOURCE = RUNS / "106_cold_fit2/best.pt"
SHA = "85ecad987d7460a639c2c4375d05327c7616cff45e8a5a407d64398291278cec"


def write(path, obj, lines=False):
    tmp = path.with_suffix(".new")
    tmp.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in obj)
        if lines
        else json.dumps(obj, allow_nan=False, indent=2),
        encoding="utf8",
    )
    tmp.replace(path)


def rank(records):
    best = max(records, key=lambda r: r["validation_return"])
    eligible = [
        r for r in records if r["val_falls"] == min(x["val_falls"] for x in records)
    ]
    return dict(
        best=best["step"],
        best_tracking=max(eligible, key=lambda r: r["tracking"])["step"],
        best_stability=max(eligible, key=lambda r: r["stability"])["step"],
    )


def publish(root, records, force=False):
    if not records:
        return
    for name, i in rank(records).items():
        path = root / (name + ".pt")
        if force or i == len(records) - 1 or not path.exists():
            save(
                path,
                torch.load(
                    root / f"step{i:03}.pt", map_location="cpu", weights_only=True
                ),
            )
    write(root / "training.jsonl", records, True)


def train(
    root=ROOT,
    resume=False,
    device="cuda",
    batch=512,
    ticks=160,
    val_ticks=600,
    steps=20,
    parent=None,
):
    torch.set_num_threads(1)
    source = SOURCE if parent is None else Path(parent)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if parent is None and digest != SHA:
        raise ValueError("106 teacher changed")
    cfg = dict(
        version=107,
        source=digest,
        seed=107000,
        validation_seed=901107,
        device=device,
        steps=steps,
        batch=batch,
        ticks=ticks,
        val_ticks=val_ticks,
        lr=0.00015,
        clip=1.0,
        patience=5,
        weight=WEIGHT,
        height_mm=HEIGHTS,
        gain=GAINS,
    )
    net = Policy().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    records = []

    def pack():
        return dict(
            model=net.state_dict(),
            opt=opt.state_dict(),
            config=cfg,
            step=len(records) - 1,
            records=records,
            best=max((r["validation_return"] for r in records), default=None),
        )

    if resume:
        ck = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
        if ck["config"] != cfg:
            raise ValueError("incompatible 107 resume")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        records = ck["records"]
        publish(root, records, True)
    else:
        ck = torch.load(source, map_location="cpu", weights_only=True)
        if ck["config"]["version"] != "106_cold_fit2_v1" or (parent is None and ck["step"] != 55):
            raise ValueError("Expected a 106 Fit2 teacher")
        net.load_state_dict(ck["model"])
        root.mkdir(parents=True, exist_ok=False)
        write(root / "recipe.json", cfg)
        save(root / "latest.pt", pack())
    stop = root / "STOP"
    print(root, cfg, flush=True)
    for i in range(len(records), steps + 1):
        if records and records[-1]["stale"] >= cfg["patience"]:
            print("early stop", records[-1]["best_step"], flush=True)
            break
        start = time.monotonic()
        row = dict(step=i)
        try:
            if stop.exists():
                raise InterruptedError
            if i:
                print("training", i, flush=True)
                net.train()
                opt.zero_grad(set_to_none=True)
                row.update(
                    rollout(
                        net,
                        trials(cfg["seed"] + i, batch, device),
                        ticks,
                        True,
                        stop,
                        weight=WEIGHT,
                    )
                )
                row["grad"] = float(
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), cfg["clip"], error_if_nonfinite=True
                    )
                )
                opt.step()
                print(row, flush=True)
            print("107 validation", i, flush=True)
            check = validate(
                net.eval(), device, stop, WEIGHT, root / f"traces{i:03}.npz", val_ticks
            )
            if stop.exists():
                raise InterruptedError
        except (KeyboardInterrupt, InterruptedError):
            print("paused, last committed step", len(records) - 1, flush=True)
            return
        write(root / f"validation{i:03}.json", check)
        row.update(
            {
                k: check[k]
                for k in (
                    "validation_return",
                    "average",
                    "tail",
                    "stability",
                    "tracking",
                )
            }
        )
        row.update(val_falls=check["falls"], seconds=round(time.monotonic() - start, 2))
        records.append(row)
        row["best_step"] = rank(records)["best"]
        row["stale"] = i - row["best_step"]
        data = pack()
        save(root / f"step{i:03}.pt", data)
        save(root / "latest.pt", data)
        publish(root, records)
        print(row, check["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--parent", type=Path, help="Use a newly trained 106 best.pt")
    p.add_argument("--steps", type=int, default=20)
    train(**vars(p.parse_args()))
