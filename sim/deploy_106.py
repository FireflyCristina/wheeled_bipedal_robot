"""Export 106 D8 and compare deployed command limiting with the 104 transfer suite."""

from concurrent.futures import ProcessPoolExecutor
import json
import torch
from distill_106 import OUT, CK, SHA
from export_104 import export
from validate_cold_104 import case, TRANSFER, probe_seeds, assess
from train_106 import hold106


class Limit106:
    def __init__(self):
        self.value = 0.0
        self.active = False

    def __call__(self, u):
        gap = u - self.value
        if (abs(self.value) > 0.35 and gap * self.value < 0) or abs(gap) > 0.35:
            self.active = True
        if abs(gap) <= 0.0075:
            self.active = False
        self.value = self.value + max(-0.0075, min(0.0075, gap)) if self.active else u
        return self.value


def check(job):
    return case(job, fixed_phase=True, speed_filter=Limit106())


def run():
    torch.set_num_threads(1)
    path = OUT / "student.pt"
    export(CK, SHA, path, 55, "106_cold_fit2_v1", "weights_106.h")
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    stop = OUT / "STOP"
    with ProcessPoolExecutor(5) as pool:
        vib = pool.submit(hold106, weights, stop)
        extra = [pool.submit(check, (weights, 4, s, m, stop)) for s, m in TRANSFER]
        checks = [
            pool.submit(check, (weights, 0, s, m, stop))
            for s in probe_seeds(0, 600000)
            for m in (False, True)
        ]
        transfer = [f.result() for f in extra]
        print(
            "transfer",
            [(r["case"], r["fall"], r["ticks"]) for r in transfer],
            flush=True,
        )
        rows = [f.result() for f in checks]
        metrics = assess(rows)
        print(metrics, flush=True)
        metrics.update(rows=rows, transfer_checks=transfer, hold106=vib.result())
    (OUT / "validation.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print("Fit2", metrics["hold106"])


if __name__ == "__main__":
    run()
