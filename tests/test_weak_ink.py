import unittest,numpy as np
from handstroke.weak_ink import hysteresis,weak_ink_review
class WeakInkTest(unittest.TestCase):
 def test_frozen_dreamer(self):
  g=np.full((16,24),248,np.uint8);g[8,3:14]=40;g[3:8,8]=168;g[2:5,17]=168;g[12,18]=168
  strong,connected,isolated=hysteresis(g,120,190)
  self.assertEqual((int(strong.sum()),int(connected.sum()),int(isolated.sum())),(11,5,4))
  self.assertFalse(np.any((strong|connected|isolated)&(g==248)))
 def test_candidate_only_and_no_blank_bridge(self):
  g=np.full((20,20),248,np.uint8);g[10,3:9]=40;g[10,9:12]=160;g[10,14:16]=160
  clean=g<=120
  r=weak_ink_review(g,clean,120,weak_delta=70)
  self.assertTrue(np.array_equal(clean,r['original_clean']))
  self.assertEqual(r['connected_weak'].sum(),3);self.assertEqual(r['isolated_weak'].sum(),2)
  self.assertFalse((r['connected_weak']|r['isolated_weak'])[10,12:14].any())
 def test_removed_strong_separate(self):
  g=np.full((20,20),248,np.uint8);g[5,5:11]=40;g[14,14]=40
  clean=g<=120;clean[14,14]=False;r=weak_ink_review(g,clean,120)
  self.assertEqual(r['removed_strong'].sum(),1);self.assertEqual(r['connected_weak'].sum(),0)
 def test_local_background_gradient(self):
  g=np.tile(np.arange(145,245,5,dtype=np.uint8),(20,1));g[10,1:5]=45;g[10,5:8]=145
  clean=g<=120;r=weak_ink_review(g,clean,120,weak_delta=40,minimum_contrast=25)
  self.assertTrue(np.array_equal(r['original_clean'],clean))
  self.assertTrue(np.all(g[r['connected_weak']]<=160))
 def test_source_coordinates_polarity(self):
  from PIL import Image
  from handstroke.weak_ink import source_review
  g=np.full((16,24),248,np.uint8);g[8,3:14]=40;g[3:8,8]=150;g[3:6,17]=150
  m=g<=120
  a=source_review(Image.fromarray(g),m,120,'dark-ink')
  b=source_review(Image.fromarray(255-g),m,120,'light-ink')
  c=source_review(Image.fromarray(255-g),m,120,'auto')
  self.assertEqual(a,b);self.assertEqual(b,c)
  self.assertFalse(a['used_for_recognition']);self.assertEqual(a['connected_weak']['mask_ink_pixels'],5)
 def test_page_limit(self):
  from PIL import Image
  from handstroke.weak_ink import source_review
  g=np.full((2001,2000),255,np.uint8)
  self.assertEqual(source_review(Image.fromarray(g),np.zeros_like(g,bool),120,'dark-ink')['status'],'review_budget')
