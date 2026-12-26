import unittest
import numpy as np
from handstroke.force_hold_brush import solve_compression,force_for,hold_path,simulate
class ForceHoldTests(unittest.TestCase):
 def test_monotone_inverse(self):
  gaps=np.array([0.,.4,1.,2.]);target=7.25
  z=solve_compression(target,gaps)
  self.assertAlmostEqual(force_for(z,gaps),target,places=9)
 def test_constant_force_root_continuity(self):
  m=np.zeros((30,40),bool);m[10,4:30]=1;m[9,7:30]=1;m[11,5:30]=1;m[12,6:9]=1;m[13,8]=1
  p=[dict(position_px=[float(x),10.],footprint_radius_px=1.8)for x in range(9,18)]
  f,_,_,g=simulate(m,p,np.zeros(2),True)
  a=[q for q in f if q['phase']=='pull'];e=[q for q in f if q['phase']=='diagonal_compression'][-1]
  self.assertEqual(e['root_px'],a[0]['root_px']);self.assertTrue(all(abs(q['total_normal_load']-e['total_normal_load'])<1e-7 for q in a))
  self.assertGreater(np.ptp([q['compression_px']for q in a]),1e-5)
  self.assertTrue(all(q['length_exceed_count']==0 for q in a))
  self.assertEqual([q['observed_centerline_px']for q in f if q['observed_centerline_px'] is not None],[q['position_px']for q in p])
  self.assertTrue(all(q['shaft_axis']==[0,0,1]for q in f))
 def test_guide_alignment_not_abrupt(self):
  p=[dict(position_px=[float(x),10.],footprint_radius_px=2.)for x in range(9,18)]
  g=dict(status='observed_geometry_candidate',scale=2.,tip_start_px=[4,10],press_root_target_px=[8,13],guide_start_px=[9,10],tangent=[1,0])
  q=hold_path(p,g,10.,10.5,True);a=[t for t in q if t['phase']=='pull'];e=[t for t in q if t['phase']=='diagonal_compression'][-1]
  self.assertEqual(e['root_px'],a[0]['root_px']);self.assertLess(a[-1]['root_px'][1],a[0]['root_px'][1])
if __name__=='__main__':unittest.main()
