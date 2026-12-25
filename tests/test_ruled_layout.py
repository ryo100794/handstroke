import unittest,numpy as np
from handstroke.ruled_layout import detect,source_layout_review
from handstroke.jpstroke import segment
class RuledTest(unittest.TestCase):
 def test_synthetic_ruled(self):
  H,W=220,160;m=np.zeros((H,W),bool)
  for y in range(2,H-2):
   for x in [2,54,106,157]:
    z=x+int((y-110)*.016);m[y,max(0,z):min(W,z+1)]=True
  for x0 in [28,80,132]:
   for y0 in [30,75,120,165]:
    m[y0-12:y0+12,x0-3:x0+3]=1;m[y0-3:y0+3,x0-14:x0+14]=1
    m[y0-6:y0-3,x0+19:x0+22]=1
  r=detect(m); self.assertEqual(r['status'],'ruled_layout_candidate')
  self.assertEqual(len(r['boxes']),12)
  self.assertTrue(np.array_equal(sum(r[k].astype(int) for k in ['text','rule','gloss','review']),m.astype(int)))
  self.assertGreater(r['rule'].sum(),0)
 def test_unruled_exact_fallback(self):
  m=np.zeros((80,80),bool);m[5:20,5:20]=1;m[35:50,5:20]=1;m[5:20,45:60]=1
  r=detect(m);self.assertEqual(r['status'],'unruled_fallback');self.assertEqual(r['boxes'],segment(m,orientation='vertical'))
  self.assertTrue(np.array_equal(r['text']|r['review'],m))
 def test_review_not_applied(self):
  m=np.zeros((32,32),bool);m[5:18,5:18]=1
  r=source_layout_review(m,'vertical');self.assertFalse(r['used_for_recognition']);self.assertEqual(r['partition_coverage'],1.0)
  self.assertEqual(sum(x['mask_ink_pixels'] for x in r['pixel_classes'].values()),int(m.sum()))
 def test_budget_and_orientation(self):
  self.assertEqual(source_layout_review(np.zeros((2001,2000),bool))['status'],'review_budget')
  self.assertEqual(source_layout_review(np.zeros((32,32),bool),'horizontal')['status'],'unsupported_orientation')
