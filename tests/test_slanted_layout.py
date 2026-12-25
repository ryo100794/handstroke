import unittest,numpy as np
from handstroke.slanted_layout import axis_slant,slanted_candidate,source_slanted_review,boundary_skeleton_audit
def toy(p=24,shear=0,vertical=True,horizontal=True):
 H=W=144;g=np.full((H,W),240,np.uint8);m=np.zeros_like(g,bool)
 if vertical:
  for y in range(H):
   for x in range(p//2,W,p):
    z=x+int(round(shear*(y-(H-1)/2)/(H-1)))
    if 0<=z<W:g[y,z]=215
 if horizontal:
  for y in range(p//2,H,p):g[y,:]=215
 for y in range(p,H-p//2,p):
  for x in range(p,W-p//2,p):m[y-2:y+3,x-1:x+2]=True
 g[m]=35
 return g,m
class SlantedTest(unittest.TestCase):
 def test_slants_and_scale_harmonics(self):
  for p,s in [(24,0),(24,4),(24,8),(12,0),(12,8)]:
   g,m=toy(p,s);r=axis_slant(g,m);self.assertIsNotNone(r);self.assertLess(abs(r['pitch']-p),1.5)
 def test_no_grid(self):
  g,m=toy(vertical=False,horizontal=False);self.assertIsNone(axis_slant(g,m));self.assertEqual(source_slanted_review(g,m)['status'],'no_confident_grid')
 def test_original_ink_partition(self):
  g,m=toy(24,8);old=m.copy();r=source_slanted_review(g,m)
  self.assertEqual(r['status'],'slanted_grid_hypothesis');q=r['hypotheses'][0]
  a=q['assigned_source_ink']['mask_ink_pixels'];b=q['residual_source_ink']['mask_ink_pixels']
  self.assertEqual(a+b,int(m.sum()));self.assertEqual(sum(x['ink']['mask_ink_pixels'] for x in q['cells']),a);self.assertTrue(np.array_equal(old,m))
 def test_single_axis(self):
  g,m=toy(24,4,horizontal=False);self.assertIsNone(slanted_candidate(g,m));self.assertEqual(source_slanted_review(g,m)['status'],'no_confident_grid')
 def test_skeleton_crossing_and_unassigned(self):
  m=np.zeros((12,12),bool);m[5,2:10]=1;owner=np.zeros(m.shape,int);owner[5,2:5]=1;owner[5,5:9]=2
  r=boundary_skeleton_audit(m,owner);self.assertEqual(r['nodes'],8);self.assertEqual(r['edges'],7);self.assertEqual(r['crossing_edges'],2);self.assertEqual(r['unassigned_nodes'],1)
 def test_budget(self):
  m=np.zeros((2001,2000),bool);self.assertEqual(source_slanted_review(m,m)['status'],'review_budget')
