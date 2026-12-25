import unittest,numpy as np
from PIL import Image
from handstroke.reference_layout import calibrate,confidence,lattice,solve,refine_long_cells,source_reference_layout_review
class FakeBank:
 def query(self,mask,mode='hybrid',k=5,exclude_prefix=None):
  if not np.any(mask):return []
  return [dict(char='一',distance=.18),dict(char='二',distance=.45)]
def fixture():
 m=np.zeros((190,155),bool)
 for x in (25,75,125):
  for y in (20,58,100,146):
   m[y-7:y+8,x-2:x+2]=1;m[y-2:y+2,x-8:x+8]=1
 m[58:101,25]=1
 return Image.fromarray(np.where(m,20,245).astype(np.uint8)),m
G=dict(max_distance=.4,min_margin=.05)
class ReferenceLayoutTest(unittest.TestCase):
 def test_gate_unknown(self):
  self.assertTrue(confidence([dict(distance=.2),dict(distance=.35)],G))
  self.assertFalse(confidence([dict(distance=.2),dict(distance=.21)],G))
  self.assertFalse(confidence([dict(distance=.45),dict(distance=.8)],G))
  self.assertFalse(confidence([],G))
 def test_calibration_abstains(self):
  r=[dict(hybrid=dict(top=[dict(distance=.2),dict(distance=.21)],rank=None))for i in range(30)]
  self.assertEqual(calibrate(r)['accepted'],0)
 def test_exact_ownership(self):
  im,m=fixture();old=m.copy();l=lattice(im,m,FakeBank(),G);self.assertIsNotNone(l);self.assertEqual(l['status'],'candidate_lattice');r=solve(l,.8,True);self.assertIsNotNone(r)
  z=refine_long_cells(r,FakeBank(),G);self.assertTrue(np.array_equal(z['assigned']|z['residual'],m));self.assertFalse(np.any(z['assigned']&z['residual']));self.assertTrue(np.array_equal(z['assigned'],r['assigned']));self.assertTrue(np.array_equal(m,old))
 def test_budget_and_mismatch(self):
  im,m=fixture();l=lattice(im,m,FakeBank(),G,max_queries=1);self.assertEqual(l['status'],'review_budget')
  r=source_reference_layout_review(im,m,FakeBank(),dict(reference_bank_sha256='x'),'y');self.assertEqual(r['status'],'calibration_bank_mismatch');self.assertEqual(r['unassigned_source']['mask_ink_pixels'],int(m.sum()))
 def test_no_confirmation_when_gate_disabled(self):
  im,m=fixture();cfg=dict(reference_bank_sha256='abc',selected='beam_split',gate=G,page_output_gate=dict(max_distance=-1.,min_margin=1.))
  r=source_reference_layout_review(im,m,FakeBank(),cfg,'abc');self.assertFalse(r['used_for_recognition']);self.assertFalse(r['used_for_ordered_reconstruction'])
  for c in r.get('cells',[]):self.assertFalse(c['output_gate_pass']);self.assertEqual(c['status'],'unconfirmed_or_unknown')
  self.assertEqual(r['source']['mask_ink_pixels'],int(m.sum()))
