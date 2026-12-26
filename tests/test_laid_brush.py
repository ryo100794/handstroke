import unittest
import numpy as np
from handstroke.laid_brush import arc,laid_span,coherent_curve,simulate
class LaidTests(unittest.TestCase):
 def test_length_bound(self):
  l=laid_span(5.,4.,10.)
  self.assertGreater(l,4.);self.assertLessEqual(l+arc(5.,4.,l)[0],10.+1e-5)
  l2=laid_span(5.,7.,10.)
  self.assertLess(l2,l)
 def test_tangent_curve_above_paper(self):
  E,l,f,C,total=coherent_curve([0,0],[5,1],[5,0],4.,10.,.8)
  p=np.asarray(C);self.assertTrue(np.all(p[:,2]>=0));self.assertEqual(p[0,2],0.);self.assertEqual(p[1,2],0.);self.assertAlmostEqual(p[-1,2],4.)
  self.assertLessEqual(total,10.+1e-5);self.assertLessEqual(l,5.)
 def test_sharp_entry_and_length_under_deeper_press(self):
  m=np.zeros((30,40),bool);m[10,4:30]=1;m[9,7:30]=1;m[11,5:30]=1;m[12,6:9]=1;m[13,8]=1
  p=[dict(position_px=[float(x),10.],footprint_radius_px=1.8)for x in range(9,28)]
  f,_,_,g=simulate(m,p,np.zeros(2),cohesion=.8)
  a=[z for z in f if z['phase']=='diagonal_compression'];first=next(z for z in f if z['phase']=='touch_pinned')
  self.assertGreater(a[-1]['outer_median_laid_length_px'],2.5)
  self.assertLess(first['outer_median_laid_length_px'],.2)
  self.assertTrue(all(z['outer_tip_distance_from_touch_px']<1e-8 for z in a))
  self.assertTrue(all(z['length_exceed_count']==0 for z in a))
  self.assertEqual([z['observed_centerline_px']for z in f if z['observed_centerline_px'] is not None],[z['position_px']for z in p])
  self.assertTrue(any(z['shaft_yaw_rad']>0 for z in f if z['phase']=='pull'))
if __name__=='__main__':unittest.main()
