import unittest
import numpy as np
from handstroke.bristle_bundle import bundle,contact_hairs,trajectory,simulate,raster
from handstroke.brush_physics import step
class TestBundle(unittest.TestCase):
 def test_outer_long_inner_short(self):
  h=bundle(1.);self.assertEqual(len(h),63)
  L=[max(x['free_length_px']for x in h if x['ring']==i)for i in range(5)]
  self.assertTrue(all(b>a for a,b in zip(L,L[1:])))
  self.assertTrue(all(np.linalg.norm(x['free_tip_xy'])<.04 for x in h))
  self.assertGreater(h[0]['k'],h[-1]['k'])
 def test_sequential_contact_and_no_air_ink(self):
  h=bundle(1.);prev=np.asarray([x['free_tip_xy']for x in h]);counts=[]
  for c in [0,.1,.5,1.,1.8]:
   a=contact_hairs(h,[0,0],prev,c,.1,1.);counts.append(sum(z['normal_load']>0 for z in a))
  self.assertEqual(counts,[0,24,42,54,63])
  z=contact_hairs(h,[0,0],prev,0.,.1,1.)
  self.assertFalse(raster((20,20),dict(hairs=z),np.zeros(2)).any())
 def test_speed_changes_actual_tip_delay(self):
  pts=[dict(position_px=[float(x),10.],footprint_radius_px=2.)for x in range(4,20)]
  f,_,_=simulate(pts,(26,26),np.zeros(2),speed_factor=.5);g,_,_=simulate(pts,(26,26),np.zeros(2),speed_factor=2.)
  a=[q for q in f if q['phase']=='pull'];b=[q for q in g if q['phase']=='pull']
  self.assertEqual([q['observed_centerline_px']for q in a],[q['observed_centerline_px']for q in b])
  self.assertEqual([q['compression_px']for q in a],[q['compression_px']for q in b])
  s=np.mean([np.mean([h['bend_px']for h in q['hairs']])for q in a]);t=np.mean([np.mean([h['bend_px']for h in q['hairs']])for q in b])
  self.assertGreater(t,s);print('same path/pressure slow/fast mean bend',s,t)
 def test_implicit_dt_convergence(self):
  def run(n):
   q=np.zeros(2)
   for i in range(1,n+1):q,_,_=step([i/n,0],q,.2,dt=1/n)
   return q
  a,b,c=[run(n)for n in (10,20,40)]
  self.assertLessEqual(np.linalg.norm(c-b),np.linalg.norm(b-a)+1e-10)
  print('dt convergence',a,b,c,np.linalg.norm(c-b))
 def test_variable_motion_and_turn(self):
  pts=[dict(position_px=[float(x),10.],footprint_radius_px=2.)for x in range(4,14)]+[dict(position_px=[13.,float(y)],footprint_radius_px=2.)for y in range(11,20)]
  q=trajectory(pts,2.);self.assertEqual(len(set(tuple(z['root_px'])for z in q[:8])),1)
  self.assertTrue(all(z['compression_px']==0 for z in q[:4]));self.assertTrue(any(z['phase']=='corner_diagonal_press'for z in q))
  self.assertGreater(max(z['command_speed_px_per_t']for z in q if z['phase']=='pull'),2.)
  self.assertTrue(all(z['shaft_axis']==[0,0,1]for z in q))
  self.assertEqual([z['observed_centerline_px']for z in q if z['observed_centerline_px'] is not None],[z['position_px']for z in pts])
if __name__=='__main__':unittest.main()
