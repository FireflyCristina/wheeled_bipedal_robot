"""Build D8 from the selected 107 teacher, with held-out whole trials."""

import hashlib
import argparse
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import torch
from train_107 import ROOT
from env_107 import trials, rollout
from distill_104 import fit, Policy
from validate_cold_104 import case
from export_104 import export

OUT = ROOT.parent / "107_deploy020"
CK = ROOT / "best.pt"
SHA = "b5a127d401875344a8bada6e73aa18eacfd389d2a4db4e858201b395c7083ccd"
VERSION = "107_gain_height"


def teacher(path=CK, digest=SHA):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Teacher changed during distillation")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"]["version"] != 107 or ck["step"] != ck["records"][-1]["best_step"]:
        raise ValueError("Expected selected 107 best.pt")
    net = Policy().eval()
    net.load_state_dict(ck["model"])
    return net.requires_grad_(False)


def lane(i, source=teacher, out=OUT):
    torch.set_num_threads(1)
    obs = []
    row = case(
        (source().state_dict(), 4 if i % 3 else 0, 12400 + i, False, out / "STOP"),
        obs,
        fixed_phase=True,
    )
    print(i, row["case"], len(obs), row["fall"], flush=True)
    return torch.cat(obs).numpy()


@torch.no_grad()
def capture(source=teacher, out=OUT):
    net = source().cuda()
    t = trials(107820, 256, "cuda")
    rows = []
    net.register_forward_pre_hook(lambda module, args: rows.append(args[0].clone()))
    _, _, live, _, _ = rollout(net, t, 240, False)
    data = torch.stack(rows, 1)
    assert torch.isfinite(data).all() and (data[:, :, :, 27] == 0.5).all()
    torch.save((data.cpu(), live.T.cpu()), out / "observations.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, default=CK)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    path, out = args.teacher.resolve(), args.out.resolve()
    digest = SHA if path == CK else hashlib.sha256(path.read_bytes()).hexdigest()
    source = partial(teacher, path, digest)
    torch.set_num_threads(1)
    source()
    step = torch.load(path, map_location="cpu", weights_only=True)["step"]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(lane, i, source, out) for i in range(24)]
        capture(source, out)
        torch.save([torch.from_numpy(f.result()) for f in jobs], out / "mj.pt")
    fit(out=out, source=source, step=step, sha=digest, version=VERSION)
    export(path, digest, out / "student.pt", step, VERSION, out / "weights_107.h")
