import unittest
import numpy as np
from handstroke.twisted_brush import rotate,simulate
from handstroke.directional_brush import simulate as base

class TwistTests(unittest.TestCase):
 def setUp(self):
  self.points=[dict(position_px=[float(x),10.],footprint_radius_px=2.)for x in range(5,24)]
  self.shape=(30,35);self.origin=np.zeros(2)
 def test_positive_yaw_rotates_right_up(self):
  np.testing.assert_allclose(rotate(np.pi/2)@np.array([1.,0.]),[0.,-1.],atol=1e-10)
 def test_zero_yaw_exact_previous_raster(self):
  a,m,_=simulate(self.points,self.shape,self.origin,0.)
  b,n,_=base(self.points,self.shape,self.origin,body_spread=.8)
  np.testing.assert_array_equal(m,n);self.assertEqual([q['outer_tip_mean_px']for q in a],[q['outer_tip_mean_px']for q in b])
 def test_torsion_sign_and_same_controls(self):
  a,m,_=simulate(self.points,self.shape,self.origin,0.);b,n,_=simulate(self.points,self.shape,self.origin,8.);c,o,_=simulate(self.points,self.shape,self.origin,-8.)
  for z in [b,c]:
   for k in ['root_px','compression_px','dt','observed_centerline_px']:
    self.assertEqual([q[k]for q in a],[q[k]for q in z])
   self.assertTrue(all(q['shaft_axis']==[0,0,1]for q in z))
  pull=[i for i,q in enumerate(a)if q['phase']=='pull']
  self.assertLess(np.mean([b[i]['outer_tip_mean_px'][1]-a[i]['outer_tip_mean_px'][1]for i in pull]),0)
  self.assertGreater(np.mean([c[i]['outer_tip_mean_px'][1]-a[i]['outer_tip_mean_px'][1]for i in pull]),0)
  self.assertFalse(np.array_equal(m,n))
 def test_entry_pinning_unchanged(self):
  a,_,_=simulate(self.points,self.shape,self.origin,8.)
  early=[q for q in a if q['phase']in ('touch_pinned','diagonal_compression')]
  self.assertTrue(all(q['shaft_yaw_rad']==0 and q['outer_stick_count']==24 and q['outer_tip_distance_from_touch_px']<1e-10 for q in early))
  self.assertTrue(all(q['instantaneous_contact_area_px2']==0 for q in a if q['contact_count']==0))
if __name__=='__main__':unittest.main()
