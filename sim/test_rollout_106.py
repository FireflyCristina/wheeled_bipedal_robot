import unittest
from dataclasses import replace
import torch
from cold_104 import policy
from rollout_106 import FIT2, World, advance, rollout


class Recompute(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_gradient(self):
        net = policy()

        def evaluate(flag):
            net.zero_grad(set_to_none=True)
            r = rollout(net, 10605, 5, 14, "cpu", True, recompute=flag)
            return r, [p.grad.clone() for p in net.parameters()]

        plain, g = evaluate(False)
        cached, h = evaluate(True)
        self.assertEqual(plain, cached)
        torch.testing.assert_close(g, h, rtol=0.0001, atol=0.000002)
        self.assertGreater(float(h[-2][2:4].norm()), 0.0)

    def test_queues(self):
        for cfg in (
            FIT2,
            replace(FIT2, imu_ms=8, servo_extra_ms=0),
            replace(FIT2, encoder_ms=7, servo_extra_ms=17),
        ):
            a, b = [World(torch.full((2,), -0.042), cfg) for _ in range(2)]
            for i in range(8):
                act = torch.tensor(
                    [[0.32, 0.1, 0.15, 0.04, 0.0, 0.0]] * 2, requires_grad=True
                )
                a.advance(act)
                advance(b, act)
                torch.testing.assert_close(a.s, b.s)
                torch.testing.assert_close(a.mem, b.mem)
                torch.testing.assert_close(
                    list(a.sensors.buffer), list(b.sensors.buffer)
                )
                torch.testing.assert_close(list(a.drive.targets), list(b.drive.targets))
                self.assertEqual(a.drive.tick, b.drive.tick)

    def test_physics(self):
        net = policy()
        with torch.no_grad():

            def loss(**kw):
                return rollout(
                    net, 10607, 5, 10, "cpu", False, plant=replace(FIT2, **kw)
                )["loss"]

            ref = loss()
            for k, v in [
                ("hub", 0.024),
                ("shear_ratio", 1.6),
                ("motor_ms", 8.0),
                ("friction_share", 0.0),
                ("imu_ms", 1),
                ("servo_extra_ms", 0),
            ]:
                self.assertNotEqual(ref, loss(**{k: v}), k)


if __name__ == "__main__":
    unittest.main()
