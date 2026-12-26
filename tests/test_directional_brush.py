import unittest
import numpy as np
from handstroke.directional_brush import simulate,coverage_hi,path
class DirectionalTests(unittest.TestCase):
 def setUp(self):
  self.points=[dict(position_px=[float(x),10.],footprint_radius_px=2.)for x in range(5,24)]
  self.f,self.m,self.h=simulate(self.points,(30,35),np.zeros(2))
 def test_simultaneous_press_pins_outer_tip(self):
  a=[q for q in self.f if q['phase'] in ('touch_pinned','diagonal_compression')]
  for q in a:self.assertLess(q['outer_tip_distance_from_touch_px'],1e-10);self.assertEqual(q['outer_stick_count'],24)
  self.assertGreater(np.linalg.norm(np.array(a[-1]['root_px'])-a[0]['root_px']),1.)
  self.assertTrue(all(y['compression_px']>x['compression_px']for x,y in zip(a,a[1:])))
 def test_initial_is_sharp_and_area_grows(self):
  a=[q for q in self.f if q['phase'] in ('touch_pinned','diagonal_compression')]
  self.assertGreater(a[0]['instantaneous_contact_area_px2'],0.)
  self.assertLess(a[0]['instantaneous_contact_area_px2'],a[-1]['instantaneous_contact_area_px2'])
  self.assertLess(a[0]['instantaneous_tip_radius_px'],a[-1]['instantaneous_tip_radius_px'])
 def test_no_air_ink_or_xy_motion_before_contact(self):
  a=self.f[:4];self.assertEqual(len(set(tuple(q['root_px'])for q in a)),1)
  self.assertTrue(all(not coverage_hi((30,35),q,np.zeros(2)).any()for q in self.f if not q['contact_count']))
 def test_transverse_body_does_not_move_tip(self):
  g,m,_=simulate(self.points,(30,35),np.zeros(2),body_spread=.8)
  self.assertEqual([q['outer_tip_mean_px']for q in self.f],[q['outer_tip_mean_px']for q in g])
  self.assertGreater(m.sum(),self.m.sum())
 def test_observation_unchanged(self):
  self.assertEqual([q['observed_centerline_px']for q in self.f if q['observed_centerline_px'] is not None],[p['position_px']for p in self.points])
  self.assertTrue(all(q['shaft_axis']==[0,0,1]for q in self.f))
if __name__=='__main__':unittest.main()
