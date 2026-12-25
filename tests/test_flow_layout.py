import unittest,numpy as np
from PIL import Image
from handstroke.flow_layout import flow_proposal,source_flow_review,_fragment_audit

def fixture():
 m=np.zeros((180,155),bool)
 for x in (25,75,125):
  for y in (20,59,97,146):
   m[y-8:y+9,x-2:x+2]=1;m[y-3:y+1,x-7:x+8]=1;m[y+9:y+12,x-3:x+2]=1
 # single continuous chain through a boundary, kept as observed connection
 m[20:60,25]=1
 # border connected paper scan edge, not evidence of a glyph
 m[:,0:3]=1;m[0:3,:]=1
 im=Image.fromarray(np.where(m,20,245).astype(np.uint8))
 return im,m
class FlowTests(unittest.TestCase):
 def test_candidate_partition(self):
  im,m=fixture();old=m.copy();r=flow_proposal(im,m)
  self.assertIsNotNone(r);a=r['owner']>0;self.assertTrue(np.array_equal(a|(m&~a),m));self.assertFalse(np.any(a&~m));self.assertTrue(np.array_equal(m,old));self.assertTrue(len(r['boxes'])>=4)
 def test_component_audit(self):
  m=np.zeros((8,8),bool);m[1:7,3]=1;o=np.zeros_like(m,dtype=int);o[1:4,3]=1;o[4:7,3]=2
  z=_fragment_audit(m,o);self.assertEqual(z['connected_source_components_split_between_owners'],1);self.assertEqual(z['source_foreground_adjacencies_between_owners'],1);self.assertFalse(z['historical_pen_lift_inferred'])
 def test_weak_never_source(self):
  im,m=fixture();r=flow_proposal(im,m);self.assertFalse(np.any(r['weak']&m));self.assertTrue(np.array_equal(m,r['source']))
 def test_product_contract(self):
  im,m=fixture();r=source_flow_review(im,m)
  self.assertFalse(r['used_for_recognition']);self.assertFalse(r['used_for_ordered_reconstruction']);self.assertEqual(r['source']['mask_ink_pixels'],int(m.sum()))
  for h in r.get('hypotheses',[]):
   self.assertEqual(h['assigned_source']['mask_ink_pixels']+h['unassigned_source']['mask_ink_pixels'],int(m.sum()))
   self.assertTrue(h['weak_contrast_not_promoted'])
 def test_budget(self):
  im,m=fixture();self.assertEqual(source_flow_review(im,m,'horizontal')['status'],'unsupported_orientation_or_polarity')
  self.assertEqual(source_flow_review(im,np.zeros((2001,2000),bool))['status'],'review_budget')
