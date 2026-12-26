import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from benchmark_packed_strokes import candidate_ownership,compare_mask
from handstroke.brush_physics import pack
class PackedStrokeReviewTest(unittest.TestCase):
 def test_nearest_and_ambiguous_partition(self):
  src=np.zeros((7,7),bool);src[2:5,1:6]=True
  c={'source':pack(src),'origin_px':[0,0],'models':[{'model':'lag','strokes':[{'stroke_index':1,'fragments':[{'points':[{'position_px':[1,2]},{'position_px':[5,2]}]}]},{'stroke_index':2,'fragments':[{'points':[{'position_px':[1,4]},{'position_px':[5,4]}]}]}]}]}
  a,b,u=candidate_ownership(c,1)
  self.assertEqual((a.sum(),b.sum(),u.sum()),(5,5,5))
  self.assertTrue(np.array_equal(a|b|u,src))
  p=src.copy();p[0,0]=True
  r=compare_mask(p,a,b,u)
  self.assertEqual((r['candidate_overlap'],r['other_candidate_overlap'],r['ambiguous_overlap'],r['outside_source']),(5,5,5,1))
if __name__=='__main__':unittest.main()
