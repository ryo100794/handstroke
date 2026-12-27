import unittest
import numpy as np
from handstroke.inverse_motion import smooth_pull,make_adjustments,phase_analysis
from handstroke.brush_physics import pack
class InverseReview(unittest.TestCase):
 def test_fade_near_nonpull(self):
  frames=[dict(phase=p)for p in ['entry']+['pull']*8+['corner']+['pull']*3+['end']]
  v=smooth_pull(frames,np.ones((len(frames),2)))
  self.assertTrue(np.all(v[[0,1,8,9,10,12,13]]==0.))
  self.assertGreater(v[4,0],0.)
 def test_horizontal_held_force_is_not_changed(self):
  src=np.ones((8,8),bool)
  f=dict(stroke_index=1,fragment_index=0,phase='pull',observed_centerline_px=[5.,5.],predicted_ink=pack(src),velocity_xyz_px_per_t=[2.,0.,0.])
  q=dict(source=pack(src),origin_px=[0,0],frames=[dict(f)for _ in range(8)])
  a=make_adjustments(q,'tracking_load')[(1,0)]
  self.assertTrue(all(x['load_factor']==1. for x in a));self.assertTrue(np.allclose(a[0]['root_offset_px'],[0,0]))
  self.assertGreater(max(np.linalg.norm(x['root_offset_px'])for x in a),0.)
 def test_partition_retains_unassigned_and_ambiguous(self):
  src=np.zeros((5,5),bool);src[2,1:4]=1;pred=src.copy();pred[2,3]=0;pred[1,0]=1
  q=dict(source=pack(src),predicted=pack(pred),origin_px=[0,0],source_reconstruction=dict(strokes=[dict(stroke_index=1,fragments=[[dict(x_px=1.,y_px=2.)]])],unassigned_paths=[dict(points=[dict(x_px=3.,y_px=2.)])]),frames=[dict(phase='pull',predicted_ink=pack(pred))])
  a=phase_analysis(q);self.assertEqual(sum(x['source']for x in a['source_partition'].values()),3)
  self.assertEqual(sum(x['missing']for x in a['source_partition'].values()),1)
  self.assertEqual(a['source_partition']['unassigned']['missing'],1);self.assertEqual(a['source_partition']['ambiguous']['source'],1)
  self.assertEqual(a['excess_by_simulated_phase']['middle'],1)
