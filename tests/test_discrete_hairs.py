import unittest
import numpy as np
from handstroke.discrete_hairs import capsule_contacts,collide,deposit,constrain_pairs,paper
class HairTests(unittest.TestCase):
 def test_crossing_capsules_separate(self):
  p=np.array([[[-1.,0.,1.],[1.,0.,1.]],[[0.,-1.,1.1],[0.,1.,1.1]]]);r=.1
  z=capsule_contacts(p,r);self.assertIsNotNone(z);self.assertAlmostEqual(z[-1].max(),.1)
  count,pen,slide,st,ex=collide(p,p.copy(),np.ones((2,2)),r,.4,True)
  self.assertEqual(count,1);q=capsule_contacts(p,r)
  self.assertTrue(q is None or q[-1].max()<1e-10)
 def test_tangent_friction_bound(self):
  base=np.array([[[0.,0.,1.],[1.,0.,1.]],[[0.,.15,1.],[1.,.15,1.]]]);old=base.copy();old[1,:,0]-=.10;W=np.ones((2,2))
  a,b=base.copy(),base.copy();z=collide(a,old,W,.1,0.,True);q=collide(b,old,W,.1,.5,True)
  self.assertGreater(z[2],q[2]);self.assertAlmostEqual(z[2]-q[2],.025,places=5)
 def test_root_and_segment_length(self):
  p=np.array([[[0.,0.,1.],[0.,0.,3.]]]);W=np.array([[0.,1.]])
  constrain_pairs(p,W,np.array([[1.]]),1,1.)
  np.testing.assert_allclose(p[0,0],[0,0,1]);self.assertAlmostEqual(np.linalg.norm(p[0,1]-p[0,0]),1.)
 def test_paper_constraint_and_no_air_ink(self):
  p=np.array([[[2.,2.,1.],[3.,2.,-.1]]]);W=np.ones((1,2));reaction=paper(p,p.copy(),W,.02,.35,.1)
  self.assertGreater(reaction,0);self.assertGreaterEqual(p[:,:,2].min(),.02-1e-12)
  p[:,:,2]=1.;self.assertFalse(deposit((8,8),p,.02,np.zeros(2)).any())
if __name__=='__main__':unittest.main()
