import unittest,numpy as np
from handstroke.cluster_layout import clusters,source_cluster_review
class ClusterReviewTest(unittest.TestCase):
 def test_variable_spacing_no_grid(self):
  m=np.zeros((180,145),bool)
  for x in (25,72,118):
   for y in (16,51,92,149):
    m[y-7:y+8,x-6:x+7]=1;m[y-12:y-10,x+2:x+4]=1
  r=clusters(m);self.assertIsNotNone(r);self.assertEqual(len(r['boxes']),12)
  self.assertTrue(np.array_equal(r['assigned']|r['residual'],m))
  self.assertTrue(np.array_equal(r['main']|r['unclassified'],m))
 def test_source_partition_and_no_invention(self):
  m=np.zeros((120,120),bool)
  for x in (21,61,101):
   for y in (20,59,100):m[y-6:y+7,x-5:x+6]=1
  m[:,1]=1 # frame/line seed exclusion never removes source
  old=m.copy();r=source_cluster_review(m);self.assertEqual(r['status'],'cluster_hypothesis');a=r['hypotheses'][0]
  self.assertEqual(a['assigned_source']['mask_ink_pixels']+a['residual_source']['mask_ink_pixels'],int(m.sum()))
  self.assertEqual(a['main_candidate']['mask_ink_pixels']+a['unclassified_source']['mask_ink_pixels'],int(m.sum()))
  self.assertTrue(np.array_equal(m,old));self.assertFalse(r['used_for_recognition'])
 def test_overlap_boundary(self):
  m=np.zeros((130,105),bool)
  for x in (24,78):
   for y in (21,65,105):m[y-10:y+11,x-9:x+10]=1
  m[21:66,24]=1
  r=clusters(m);self.assertIsNotNone(r);self.assertTrue(np.array_equal(r['assigned']|r['residual'],m))
  self.assertFalse(np.any(r['assigned']&r['residual']))
 def test_budget_and_orientation(self):
  self.assertEqual(source_cluster_review(np.zeros((2001,2000),bool))['status'],'review_budget')
  self.assertEqual(source_cluster_review(np.zeros((30,30),bool),'horizontal')['status'],'unsupported_orientation')
