import unittest
import numpy as np
from handstroke.ordered_route_candidates import review,arc_sample
from handstroke.reconstruction import reconstruct_from_label,ordered_templates
from handstroke.stroke import mask_paths
from handstroke.jpstroke import graph,thin
class OrderedRouteReviewTest(unittest.TestCase):
 def test_crossing_all_candidates_graph_and_baseline(self):
    m=mask_paths(ordered_templates('kanjivg.zip','十'));r=review(m,'十','kanjivg.zip')
    self.assertEqual(r['baseline'],reconstruct_from_label(m,'十','kanjivg.zip'))
    p,row,col,_,_=graph(thin(np.pad(m,1)));edges={(tuple(p[a]-1),tuple(p[b]-1))for a,b in zip(row,col)}
    for s in r['strokes']:
     self.assertNotEqual(s['best_id'],'reverse_diagnostic')
     for c in s['candidates']:
      for q in c['parts']:
       for a,b in zip(q,q[1:]):self.assertIn((tuple(a),tuple(b)),edges)
 def test_real_gap_is_not_a_new_edge(self):
    m=np.zeros((64,64),bool);m[31,5:24]=True;m[31,40:59]=True;r=review(m,'一','kanjivg.zip')
    self.assertTrue(r['baseline_unchanged'])
    for s in r['strokes']:
     for c in s['candidates']:
      for f in c['parts']:
       self.assertTrue(all(np.linalg.norm(np.array(a)-b)<1.5 for a,b in zip(f,f[1:])))
 def test_overlarge_review_before_routing(self):
    r=review(np.ones((500,500),bool),'十','kanjivg.zip')
    self.assertEqual(r['status'],'review_budget')
    self.assertEqual(r['review']['mask_ink_pixels'],250000)
    self.assertEqual(r['strokes'],[])
 def test_unknown_no_route(self):
    self.assertEqual(review(np.zeros((4,4),bool),None,'kanjivg.zip')['status'],'review_no_label')
if __name__=='__main__':unittest.main()
