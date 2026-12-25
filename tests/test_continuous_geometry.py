import unittest,numpy as np,base64,hashlib
from handstroke.continuous_geometry import continuous_geometry_review,geom_paths
from handstroke.jpstroke import thin,graph
class ContinuousGeometryTests(unittest.TestCase):
 def verify(self,m):
  c=continuous_geometry_review(m,(10,20));s=thin(np.pad(m,1));p,r,q,l,d=graph(s);edges={tuple(sorted((tuple(p[a]+[9,19]),tuple(p[b]+[9,19]))))for a,b in zip(r,q)};seen=set()
  for path in c['paths']:
   a=[tuple(q)for q in path['points_px']]
   for u,v in zip(a,a[1:]):
    e=tuple(sorted((u,v)));self.assertNotIn(e,seen);seen.add(e)
  self.assertEqual(seen,edges);self.assertFalse(c['historical_order_observed']);self.assertFalse(c['used_for_recognition']);return c
 def test_cross(self):
  m=np.zeros((21,21),bool);m[2:19,10]=1;m[10,2:19]=1;c=self.verify(m)
  self.assertEqual(c['stats']['geometric_pairs'],2);self.assertEqual(len(c['paths']),2);self.assertEqual(c['stats']['pairs_in_path_interior'],2)
 def test_elbow_and_loop(self):
  m=np.zeros((21,21),bool);m[2:18,2]=1;m[2,2:18]=1;m[17,2:18]=1;m[2:18,17]=1;self.verify(m)
 def test_disconnected_and_isolated(self):
  m=np.zeros((21,21),bool);m[2:8,10]=1;m[13:19,10]=1;m[2,3]=1;c=self.verify(m);self.assertEqual(len(c['paths']),3)
 def test_no_false_diagonal_rejoin(self):
  m=np.zeros((21,21),bool);m[2:10,10]=1;m[11:19,10]=1;c=self.verify(m);self.assertEqual(len(c['paths']),2)
 def test_bound(self):
  m=np.ones((20,20),bool);c=continuous_geometry_review(m,max_pixels=10);self.assertEqual(c['status'],'review_budget');self.assertEqual(c['source'],c['source_unassigned'])
