"""Paired plant and command metrics. Task indices match validate_107r2.py."""

import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / "results/107r2"


def report():
    data = np.load(OUT / "trials.npz")
    mode, h, g, bias, task = data["grid"].T
    v, yaw, rate, fall, p, b, d, u, raw, w, common, pitch = data["trace"].transpose(
        2, 0, 1
    )
    assert np.max(abs(u)) <= 0.75001
    assert np.allclose(
        data["grid"][:, 1:].reshape(4, -1, 4), data["grid"][: len(task) // 4, 1:]
    )

    def vib(i, j):
        x = np.degrees(rate[i:j])
        win = np.hanning(len(x))
        spec = np.fft.rfft((x - x.mean(0)) * win[:, None], axis=0)
        f = np.fft.rfftfreq(len(x), 0.005)
        return np.sqrt(
            2
            * (abs(spec[(f >= 8) & (f <= 35)]) ** 2).sum(0)
            / (len(x) * (win**2).sum())
        )

    stand = vib(1400, 1600)
    brake = vib(1500, 1760)
    start = vib(1000, 1120)
    stops = vib(1140, 1230)
    steady = v[1400:1500].mean(0) * task
    drift = abs(np.degrees(w[1280:1680].mean(0)))
    delta = abs(v[1500:].sum(0) * 0.005)
    out = {}
    paired = np.tile((fall[-1].reshape(4, -1) == 0).all(0), 4)
    print("paired survivors per arm", paired.sum() // 4)
    cut = abs(raw - common) * 6.5
    # Recovery = first 100 ms with speed within 0.06 m/s following force release.
    stable = np.lib.stride_tricks.sliding_window_view(
        abs(v[1116:]) < 0.06, 20, axis=0
    ).all(-1)
    recovery = np.where(stable.any(0), stable.argmax(0) * 5, (len(v) - 1116) * 5)
    for k, name in enumerate(["off", "A", "B", "C"]):
        lanes = mode == k
        good = lanes & paired
        hold = good & (task == 0)
        drive = good & (abs(task) == 1)
        turn = good & (task == 2)
        push = good & np.isin(task, [3, 6, 7])

        def mean(x, m):
            return round(float(x[m].mean()), 5) if m.any() else None

        metrics = dict(
            trials=int(lanes.sum()),
            falls=int(fall[-1, lanes].sum()),
            failed=data["grid"][lanes & (fall[-1] > 0)].round(3).tolist(),
            spin_dps=mean(drift, hold),
            stand_dps=mean(stand, hold),
            stand_p90=float(np.percentile(stand[hold], 90)),
            low_high_gain_dps=mean(stand, hold & (h < 0.09) & (g > 1.1)),
            brake_dps=mean(brake, drive),
            turn_start_dps=mean(start, turn),
            turn_end_dps=mean(brake, turn),
            repeat_stop_dps=mean(stops, good & (task == 5)),
            turn_speed=mean(w[1380:1480].mean(0), turn),
            stop_travel_m=mean(delta, drive),
            stop_max_m=float(delta[drive].max()),
            speed=mean(steady, drive),
            speed500=mean(task * v[1099], drive),
            backward_after_reverse=mean(-v[1499], good & (task == 4)),
            command60_max_V=float(cut[1000:1012, drive | turn].max()),
            restart60_max_V=float(cut[1230:1242, good & (task == 5)].max()),
            reverse60_max_V=float(cut[1380:1392, good & (task == 4)].max()),
            push60_max_V=float(cut[1100:1112, push].max()),
            push60_mean_V=mean(cut[1100:1112].mean(0), push),
            push_recovery_ms=mean(recovery, push),
            unrecovered=int((push & ~stable.any(0)).sum()),
            peak_lean_push_deg=mean(
                np.degrees(abs(pitch[1100:1300] - pitch[1080:1100].mean(0)).max(0)),
                push,
            ),
            peak_command=float(abs(u[:, lanes]).max()),
        )
        print(name, {k: v for k, v in metrics.items() if k != "failed"})
        out[name] = metrics
    (OUT / "report.json").write_text(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    report()
