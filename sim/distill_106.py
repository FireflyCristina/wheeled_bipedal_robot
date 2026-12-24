"""Generate 106 on-policy observations and distill the selected cold teacher."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import hashlib
import torch
import distill_104 as base
from rollout_106 import World, FIT2
from scene_103 import external
from long_104 import sequences

ROOT = Path(__file__).parent
CK = ROOT / "runs/106_cold_fit2/best.pt"
SHA = "85ecad987d7460a639c2c4375d05327c7616cff45e8a5a407d64398291278cec"
OUT = ROOT / "runs/106_deploy055"


def teacher():
    assert hashlib.sha256(CK.read_bytes()).hexdigest() == SHA
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    assert ck["step"] == 55 and ck["config"]["plant"] == vars(FIT2)
    t = base.Policy().eval()
    t.load_state_dict(ck["model"])
    return t.requires_grad_(False)


@torch.no_grad()
def lane(i):
    from validate_cold_104 import case

    torch.set_num_threads(1)
    obs = []
    row = case(
        (teacher().state_dict(), 4 if i % 3 else 0, 12400 + i, False, OUT / "STOP"),
        obs,
        fixed_phase=True,
    )
    print(i, row["case"], len(obs), row["fall"], flush=True)
    return torch.cat(obs).numpy()


@torch.no_grad()
def capture():
    torch.set_num_threads(1)
    t = teacher()
    b = 60
    initial, cmd, push = sequences(106055, b, 480, 0.7)
    e = World(
        torch.atan2(-initial.s.rotation[:, 2, 0], initial.s.rotation[:, 2, 2]),
        FIT2,
        speed=initial.s.velocity[:, 0],
        rate=initial.s.velocity[:, 4],
        scale=initial.scale,
        terrain=initial.terrain,
        bias=initial.bias,
    )
    cmd[:, ::6, 2] = 0.123
    rows = []
    valid = []
    for i, c in enumerate(cmd):
        x = e.observe(c)
        valid.append(~e.fall)
        rows.append(x.clone())
        a = t(x)
        jitter = torch.randn_like(a) * 0.016
        jitter[::3] = 0
        jitter[:, 4:] = 0
        a = (a + jitter).clamp(-1, 1)
        if i % 4:
            a[:, 2:] = e.old[:, 2:]
        e.advance(a, external(e.s, push[i]))
        if i % 80 == 79:
            print("106", i + 1, int(e.fall.sum()), flush=True)
    data = torch.stack(rows, 1)
    mask = torch.stack(valid, 1)
    assert torch.isfinite(data[mask]).all() and (data[:, :, :, 27] == 0.5).all()
    torch.save((data, mask), OUT / "observations.pt")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if "--data" in sys.argv:
        with ProcessPoolExecutor(4) as pool:
            mj = [pool.submit(lane, i) for i in range(24)]
            capture()
            torch.save([torch.from_numpy(f.result()) for f in mj], OUT / "mj.pt")
    else:
        base.fit(out=OUT, source=teacher, step=55, sha=SHA, version="106_cold_fit2_v1")
