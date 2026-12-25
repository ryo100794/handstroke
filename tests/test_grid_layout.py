import unittest
import numpy as np
from handstroke.grid_layout import faint_candidate, source_grid_review, contact_count, candidates
class GridLayoutTest(unittest.TestCase):
 def test_faint_grid_preserves_true_ink(self):
  g=np.full((200,200),240,np.uint8);m=np.zeros_like(g,bool)
  for y in [1,50,100,150,198]:g[y,:]=221
  for x in [1,50,100,150,198]:g[:,x]=221
  for y in [25,75,125,175]:
   for x in [25,75,125,175]:m[y-7:y+8,x-3:x+4]=1
  g[m]=20;old=m.copy()
  r=faint_candidate(g,m);self.assertIsNotNone(r);self.assertEqual(len(r['boxes']),16)
  self.assertTrue(np.array_equal(r['assigned']|r['residual'],m));self.assertFalse(np.any(r['assigned']&r['residual']))
  self.assertTrue(np.array_equal(old,m))
 def test_no_grid_or_orientation(self):
  g=np.full((100,100),240,np.uint8);m=np.zeros_like(g,bool);m[20:35,20:35]=1;g[m]=20
  self.assertIsNone(faint_candidate(g,m))
  self.assertEqual(source_grid_review(g,m,'horizontal')['status'],'unsupported_orientation_or_polarity')
  self.assertEqual(source_grid_review(g,m,polarity='auto')['status'],'unsupported_orientation_or_polarity')
 def test_contact_is_independent_of_coverage(self):
  m=np.zeros((10,10),bool);m[5,3:7]=1
  cells=[(0,0,5,10),(5,0,10,10)]
  b,c,a,r=candidates(m,cells);self.assertEqual(contact_count(m,c)['total'],1)
  self.assertTrue(np.array_equal(a|r,m));self.assertFalse(np.any(a&r))
 def test_budget(self):
  m=np.zeros((2001,2000),bool)
  self.assertEqual(source_grid_review(np.zeros_like(m),m)['status'],'review_budget')
