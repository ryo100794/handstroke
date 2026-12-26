import unittest
import numpy as np
from handstroke.entry_geometry import entry_geometry,simulate
class EntryGeometryTests(unittest.TestCase):
 def setUp(self):
  self.m=np.zeros((30,40),bool)
  self.m[10,4:30]=1;self.m[9,7:30]=1;self.m[11,5:30]=1;self.m[12,6:9]=1;self.m[13,8]=1
  self.p=[dict(position_px=[float(x),10.],footprint_radius_px=1.8)for x in range(9,28)]
 def test_observed_apex_not_guide(self):
  g=entry_geometry(self.m,self.p,np.zeros(2))
  self.assertEqual(g['status'],'observed_geometry_candidate');self.assertEqual(g['tip_start_px'],[4.,10.]);self.assertEqual(g['guide_start_px'],[9.,10.]);self.assertGreater(g['press_root_target_px'][1],g['tip_start_px'][1])
 def test_unsupported_vertical(self):
  p=[dict(position_px=[10.,float(y)],footprint_radius_px=2.)for y in range(5,20)]
  self.assertEqual(entry_geometry(self.m,p,np.zeros(2))['status'],'unsupported_direction')
 def test_virtual_start_keeps_order_and_yaw(self):
  f,_,_,g=simulate(self.m,self.p,np.zeros(2),'apex',8.)
  self.assertEqual([q['observed_centerline_px']for q in f if q['observed_centerline_px'] is not None],[p['position_px']for p in self.p])
  self.assertTrue(all(q['shaft_axis']==[0,0,1]for q in f))
  self.assertTrue(any(q['shaft_yaw_rad']>0 for q in f if q['phase']=='pull'))
  self.assertTrue(all(q['shaft_yaw_rad']==0 for q in f if q['phase']=='diagonal_compression'))
  self.assertEqual(g['historical_start_confirmed'],False)
if __name__=='__main__':unittest.main()
