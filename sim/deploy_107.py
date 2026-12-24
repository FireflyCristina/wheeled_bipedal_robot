"""Evaluate the exported D8 in 107 and in the firmware-limited transfer suite."""

import json
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from distill_107 import OUT, CK, SHA, Policy
from validate_107 import validate
from env_107 import WEIGHT
from deploy_106 import check, TRANSFER, probe_seeds, assess

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, default=CK)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    digest = SHA if args.teacher.resolve() == CK else hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    if hashlib.sha256(args.teacher.read_bytes()).hexdigest() != digest:
        raise ValueError("Teacher checksum mismatch")
    torch.set_num_threads(1)
    ck = torch.load(OUT / "student.pt", map_location="cpu", weights_only=True)
    if ck["teacher_sha256"] != digest or ck["step"] != torch.load(args.teacher, map_location="cpu", weights_only=True)["step"]:
        raise ValueError("Student does not match the requested teacher")
    weights = ck["model"]
    net = Policy(width=8).eval()
    net.load_state_dict(weights)
    stop = OUT / "STOP"
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(check, (weights, 4, s, m, stop)) for s, m in TRANSFER]
        cases = [
            pool.submit(check, (weights, 0, s, m, stop))
            for s in probe_seeds(0, 600000)
            for m in (False, True)
        ]
        report = validate(net.cuda(), "cuda", stop, WEIGHT, OUT / "traces.npz")
        print(report["all"], report["validation_return"], flush=True)
        (OUT / "validation107.json").write_text(
            json.dumps(report, allow_nan=False, indent=2)
        )
        rows = [x.result() for x in cases]
        extra = [x.result() for x in jobs]
        metrics = assess(rows)
        print(metrics, [(x["case"], x["fall"]) for x in extra], flush=True)
        metrics.update(rows=rows, transfer_checks=extra)
        (OUT / "validation.json").write_text(
            json.dumps(metrics, allow_nan=False, indent=2)
        )
