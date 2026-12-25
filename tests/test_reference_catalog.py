import unittest,numpy as np
from handstroke.historical_reference import HistoricalReference,describe
from handstroke.reference_catalog import *
class CatalogTests(unittest.TestCase):
 def setUp(self):
  a=np.zeros((20,20),bool);a[2:18,10]=1
  b=np.zeros_like(a);b[10,2:18]=1
  self.a=a;self.b=b
  self.f=[describe(a),describe(b),describe(a)]
 def test_merge_disjoint_and_duplicate(self):
  x=HistoricalReference(self.f[:2],['一','二'],['A/p1','B/p1'])
  y=HistoricalReference(self.f[2:],['一'],['C/p1'])
  z=merge_banks(x,y);self.assertEqual(len(z.ids),3)
  self.assertRaises(ValueError,merge_banks,x,x)
 def test_rank_and_distinct_page(self):
  b=HistoricalReference(self.f,['一','二','一'],['A/x','B/x','A/y'])
  q=EvidenceBank(b).query(self.a)
  self.assertEqual(q[0]['char'],'一');self.assertEqual(q[0]['supporting_pages'],1)
  z=b.query(self.a);self.assertEqual([x['char']for x in q],[x['char']for x in z]);self.assertEqual([x['distance']for x in q],[x['distance']for x in z])
  self.assertEqual(EvidenceBank(b).query(self.a,exclude_prefix='A')[0]['char'],'二')
 def test_no_false_accept_if_gate_ineligible(self):
  c=[dict(nearest_distance=.1,distance=.1,supporting_pages=2),dict(distance=.3)]
  rr=[dict(candidates=c,rank=None,unknown=True)]*24
  g=calibrate_open_set(rr);self.assertFalse(g['eligible']);self.assertFalse(accept(c,g))
 def test_two_pages_support(self):
  b=HistoricalReference(self.f,['一','二','一'],['A/x','B/x','C/y'])
  self.assertEqual(EvidenceBank(b).query(self.a)[0]['supporting_pages'],2)
  self.assertEqual(len(subset(b,lambda x:x.startswith('C')).labels),1)
 def test_gate_fingerprint(self):
  x=dict(reference_bank_sha256='known',order='nearest',context='explicit_roi',gate=dict(max_distance=.2,min_margin=.1,min_pages=1,eligible=True))
  self.assertEqual(validated_gate(x,'known','nearest')['max_distance'],.2)
  self.assertRaises(ValueError,validated_gate,x,'other','nearest')
  x['gate']['eligible']=False;self.assertLess(validated_gate(x,'known','nearest')['max_distance'],0)
