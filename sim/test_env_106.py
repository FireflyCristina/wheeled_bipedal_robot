import unittest
import torch
from env_106 import Config, World
from env_103 import World as Old


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(321)
        self.p = torch.tensor([-0.042], dtype=torch.double)

    def test_geometry(self):
        e = World(self.p)
        legacy = Old(self.p)
        self.assertAlmostEqual(legacy.t.radius, 0.0315)
        self.assertAlmostEqual(e.t.sag, 0.0015516296129672256)
        self.assertAlmostEqual(e.t.thickness, 0.0065)
        self.assertAlmostEqual(e.odometry_radius, legacy.t.radius - legacy.t.sag)
        self.assertAlmostEqual(float(e.m.masses.sum()), float(legacy.m.masses.sum()))
        self.assertAlmostEqual(
            float(e.m.wheel_I[1, 1]), (0.0265**2 + 0.22 * 0.033**2) / 2
        )
        _, _, patch = e.t.loads(e.m, e.s, e.mem)
        self.assertLess(abs(float(patch.force_n.sum()) / e.t.material.load - 2), 0.01)
        with self.assertRaises(ValueError):
            Config(hub=0.032)

    def test_delay(self):
        e = World(self.p, Config(command_ms=2, servo_extra_ms=6))
        init = e.s.hip
        action = self.p.new_tensor([[0.6, 0, 0.8, 0, 0, 0]])
        for k in range(10):
            e.drive.step(e.s, action if k % 5 == 0 else None)
            self.assertEqual(bool((e.drive.volts != 0).any()), k >= 2)
            self.assertEqual(bool((e.drive.servo != init).any()), k >= 8)

    def test_readout(self):
        e = World(self.p, Config(imu_ms=4, encoder_ms=2))
        e.sensors.gyro.zero_()
        for i in range(5):
            e.sensors.capture(
                e.s._replace(velocity=e.s.velocity + i, axle=e.s.axle + i * 0.01)
            )
        x = e.observe(self.p.new_tensor([[0, 0, 0.1, 0]]))
        self.assertAlmostEqual(float(x[0, 0, 1]), 0.5)
        self.assertAlmostEqual(float(x[0, 0, 5]) * 20, 0.65 * 0.03 / 0.005, delta=0.11)
        self.assertTrue((x[:, :, 27] == 0.5).all())

    def test_gradient(self):
        e = World(self.p)
        a = self.p.new_tensor([[0.42, 0.1, -0.38, 0.0, 0.0, 0.0]], requires_grad=True)
        cmd = self.p.new_tensor([[0, 0, 0.1, 0]])
        for _ in range(4):
            e.observe(cmd)
            e.advance(a)
        loss = e.observe(cmd)[0, 0, 1] + e.s.velocity[0, 0]
        g = torch.autograd.grad(loss, a)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(abs(float(g[0, 0])), 1.0e-6)


if __name__ == "__main__":
    unittest.main()
