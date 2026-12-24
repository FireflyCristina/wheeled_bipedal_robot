import torch
from env_107 import trials, rollout, bandpass
from validate_107 import score, validate
from policy_100 import Policy
from train_104 import measure
from pitch_104 import mechanical_trim


def check():
    torch.set_num_threads(1)
    t = trials(107001, 512, "cpu")
    e = t.e
    torch.testing.assert_close(measure(e)[:, 2], t.h)
    torch.testing.assert_close(e.drive.h, t.h[:, None].expand(-1, 2))
    torch.testing.assert_close(e.old[:, 2], (t.h - 0.11) / 0.025)
    assert all(x is e.s for x in e.sensors.buffer)
    assert all(torch.equal(x, e.s.hip) for x in e.drive.targets)
    assert (measure(e)[:, 4] - mechanical_trim(e.m, e.s)).abs().max() < 0.066
    torch.testing.assert_close(
        e.drive.gain, t.gains * e.drive.a["wheel_torque_per_v_nm"]
    )
    e.drive.volts.fill_(1.0)
    torch.testing.assert_close(e.drive.demand(e.drive.volts * 0), e.drive.gain)
    assert ((t.h < 0.095) & (t.gains.mean(1) > 1.2)).any()
    x = e.observe(t.segments[0])
    torch.testing.assert_close(x[:, 0, 7], (t.h - 0.1) / 0.025)
    torch.testing.assert_close(x[:, 0, 5:7], e.s.velocity[:, 10:] / 20)
    assert (x[:, 0, 27] == 0.5).all()
    f = torch.arange(160)[:, None, None] * 0.005
    for hz, high in [(2, False), (16, True), (60, False)]:
        assert bool(bandpass((f * 6.283185 * hz).sin()).square().mean() > 0.35) == high
    net = Policy()
    grads = []
    for checkpoint in (True, False):
        t = trials(107001, 12, "cpu")
        t.start.zero_()
        net.zero_grad()
        info = rollout(net, t, 12, True, recompute=checkpoint)
        grads.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
        assert info["loss"] > 0 and torch.isfinite(grads[-1]).all()
    torch.testing.assert_close(*grads, atol=2e-6, rtol=2e-4)
    live = torch.ones(10, 5, dtype=torch.bool)
    live[2:, 0] = False
    r, s, tail = score(torch.zeros_like(live, dtype=torch.float), live)
    assert abs(float(s) - 0.648) < 1e-6 and abs(float(tail) - 0.2) < 1e-6
    a = validate(net, "cpu", None, 0.25, ticks=12)
    assert a == validate(net, "cpu", None, 0.25, ticks=12)
    assert a["all"]["n"] == 756
    print(
        "107 initialization, gain, observation, spectrum, impulse gradients, fixed selector OK"
    )


if __name__ == "__main__":
    check()
