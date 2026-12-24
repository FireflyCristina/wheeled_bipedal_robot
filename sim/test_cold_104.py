import unittest
import torch
from cold_104 import samples,policy,terms,rollout,TRIM


class Cold(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_distribution(self):
        e,c,x,park=samples(104070,512,'cpu')
        self.assertEqual(int(park.sum()),42)
        self.assertTrue((x[~park]==0).all() and x.abs().max()<=.05)
        self.assertTrue((c[:,0].abs()<=.35).all() and (c[:,1].abs()<=1.2).all())
        room=.0825*c[:,3].sin().abs()
        self.assertTrue((c[:,2]-room>=.085-1e-6).all() and (c[:,2]+room<=.135+1e-6).all())
        torch.testing.assert_close(e.odo,x)
        self.assertTrue((e.drive.gain[:,0]==e.drive.gain[:,1]).all())

    def test_parking(self):
        e,c,x,park=samples(2,12,'cpu')
        e.sensors.wheel.zero_()
        e.sensors.encoder=e.s.axle
        f=e.observe(c)
        torch.testing.assert_close(f[:,0,9],x/.15)
        a=e.old.clone()
        z=terms(e,c,a,torch.full_like(x,.08),park)
        torch.testing.assert_close(z[:,6],park.float())
        v=e.s.velocity
        torch.testing.assert_close(z[:,1],((v[:,0]-c[:,0])/.23).square())
        torch.testing.assert_close(z[:,2],((v[:,5]-c[:,1])/.65).square())

    def test_recompute(self):
        torch.manual_seed(33)
        net=policy()
        def grads(recompute):
            net.zero_grad(set_to_none=True)
            r=rollout(net,99,4,10,'cpu',True,recompute=recompute)
            return r,[p.grad.clone() for p in net.parameters()]
        state,ref=grads(False)
        actual,g=grads(True)
        self.assertEqual(state,actual)
        torch.testing.assert_close(g,ref,atol=2e-6,rtol=1.e-4)
        self.assertGreater(g[-2][:4].norm(),0.)
        self.assertEqual(g[-2][4:].norm(),0.)


if __name__=='__main__':
    unittest.main()
