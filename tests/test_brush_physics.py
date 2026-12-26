import unittest
import numpy as np
from handstroke.brush_physics import step,commands,simulate,stamp

class TestPhysics(unittest.TestCase):
 def test_quasistatic_fixture(self):
  q=np.zeros(2);out=[]
  for x in [0,.2,.5,.8]:
   q,N,r=step([x,0],q,1.,dt=100,k=1,c=1e-5,mus=.3,muk=.3);out.append(q[0])
  np.testing.assert_allclose(out,[0,0,.2,.5],atol=1e-6)
  q,N,r=step([.8,0],q,.1,dt=100,k=1,c=1e-5,mus=.3,muk=.3)
  self.assertAlmostEqual(q[0],.77,places=6)
 def test_friction_force_and_viscosity(self):
  q,N,r=step([1,0],[0,0],10.)
  self.assertEqual(r,"stick");self.assertEqual(q[0],0.)
  a,_,_=step([1,0],[0,0],.1,c=.1);b,_,_=step([1,0],[0,0],.1,c=1.)
  self.assertGreater(a[0],b[0])
  z,_,_=step([1,0],[0,0],.1,mus=0,muk=0);self.assertGreater(z[0],a[0]*.5)
 def test_rotation(self):
  r=np.array([1,2]);q=np.array([.1,.4]);R=np.array([[0,-1],[1,0]])
  a,_,_=step(r,q,1.);b,_,_=step(R@r,R@q,1.);np.testing.assert_allclose(R@a,b)
 def test_no_ink_while_unloaded(self):
  q,N,r=step([2,0],[0,0],0.);self.assertEqual(N,0);self.assertEqual(r,"air");self.assertGreater(q[0],0)
  self.assertFalse(stamp((5,5),dict(normal_load=0),np.zeros(2)).any())
 def test_vertical_drop_and_corner_same_guide(self):
  pts=[dict(position_px=[float(x),10.],footprint_radius_px=2.)for x in range(4,14)]+[dict(position_px=[13.,float(y)],footprint_radius_px=2.)for y in range(11,20)]
  C=commands(pts,.45);self.assertTrue(all(np.array_equal(C[0][0],i[0])for i in C[:6]));self.assertTrue(all(i[1]==0 for i in C[:3]));self.assertTrue(any(i[2]=="corner_diagonal_press"for i in C))
  f,p=simulate(pts,np.zeros((30,30),bool),np.zeros(2),radius_mode="compression")
  self.assertEqual([i["observed_centerline_px"]for i in f if i["observed_centerline_px"]is not None],[i["position_px"]for i in pts])
  self.assertTrue(all(i["shaft_axis"]==[0,0,1]for i in f));self.assertTrue(all(i["radius_px"]==0 for i in f if i["normal_load"]==0))
  self.assertTrue(p.any())
if __name__=="__main__":unittest.main()
