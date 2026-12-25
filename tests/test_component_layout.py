import unittest,numpy as np
from scipy import ndimage as ndi
from handstroke.component_layout import review,source_component_review
def fixture():
 m=np.zeros((220,156),bool)
 for x in (23,79,134):
  for y in (20,75,130,188):
   m[y-9:y+10,x-8:x+9]=1
   m[y-16:y-13,x-6:x-2]=1
   m[y-6:y-1,x+14:x+15]=1
   m[y+4:y+9,x+14:x+15]=1
 return m
class ComponentLayoutTests(unittest.TestCase):
 def test_exact_partition_and_single_owner(self):
  m=fixture();old=m.copy();r=review(m)
  self.assertIsNotNone(r);self.assertTrue(np.array_equal(r['cls']>0,m));self.assertTrue(np.array_equal(m,old));self.assertTrue(np.array_equal(r['owner']>0,r['main']))
  l,n=ndi.label(m,np.ones((3,3)))
  for i in range(1,n+1):
   self.assertEqual(len(np.unique(r['cls'][l==i])),1)
   self.assertLessEqual(len(np.unique(r['owner'][l==i])),1)
 def test_no_blank_paint_and_evidence(self):
  m=fixture();m[:,0]=1;m[:,51]=1;m[:,106]=1;m[:,155]=1;r=source_component_review(m);self.assertFalse(r['used_for_recognition']);self.assertFalse(r['used_for_ordered_reconstruction'])
  if r['status']=='exclusive_component_hypothesis':self.assertEqual(sum(v['mask_ink_pixels'] for v in r['parts'].values()),int(m.sum()))
  else:self.assertEqual(r['unresolved_source']['mask_ink_pixels'],int(m.sum()))
  self.assertEqual(r['source']['mask_ink_pixels'],int(m.sum()))
 def test_crossing_rule_unresolved_preserved(self):
  m=fixture();m[20:76,23]=1;r=review(m);self.assertIsNotNone(r)
  self.assertTrue(np.array_equal(r['cls']>0,m));self.assertGreater(int((r['cls']==4).sum()+(r['cls']==3).sum()),0)
 def test_unruled_scope(self):
  m=fixture();r=source_component_review(m);self.assertEqual(r['status'],'not_ruled_annotation_layout');self.assertEqual(r['source']['mask_ink_pixels'],int(m.sum()))
 def test_budget_orientation(self):
  self.assertEqual(source_component_review(np.zeros((30,30),bool),'horizontal')['status'],'unsupported_orientation')
  self.assertEqual(source_component_review(np.zeros((2001,2000),bool))['status'],'review_budget')
