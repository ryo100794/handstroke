import unittest,numpy as np
from handstroke.relation_index import geometry,signature,directed,compare,complexity,complexity_penalty
class RelationTest(unittest.TestCase):
 def test_fragmentation_not_false_missing_support(self):
    a=geometry(np.array([[.1,.2,.8,0,.8,0]]))
    b=geometry(np.array([[.1,.2,.4,0,.4,0],[.5,.2,.4,0,.4,1]]))
    self.assertLess(directed(a,b)[0],1e-6);self.assertLess(directed(b,a)[0],1e-6)
 def test_long_angle_and_isolated_mark(self):
    g=geometry(np.array([[.1,.2,.8,0,.8,0],[.8,.9,0,0,0,1]]))
    b=geometry(np.array([[.1,.2,.8,0,.8,0]]))
    self.assertGreater(directed(g,b)[1],.5)
    self.assertLess(compare(g,g,signature(g),signature(g))['total'],1e-6)
 def test_complexity_fragment_invariance(self):
    a=geometry(np.array([[.1,.2,.8,0,.8,0]]))
    b=geometry(np.array([[.1,.2,.4,0,.4,0],[.5,.2,.4,0,.4,1]]))
    self.assertEqual(complexity_penalty(complexity(a),complexity(b))[0],0.)
    c=geometry(np.array([[.1,.2,.8,0,.8,0],[.1,.5,.8,0,.8,1],[.1,.8,.8,0,.8,2]]))
    self.assertGreater(complexity_penalty(complexity(a),complexity(c))[0],.7)
 def test_crossing_position_relation(self):
    a=geometry(np.array([[.1,.5,.8,0,.8,0],[.5,.1,0,.8,.8,1]]))
    b=geometry(np.array([[.1,.2,.8,0,.8,0],[.5,.3,0,.6,.6,1]]))
    self.assertGreater(a['crossing'][0,1],.9);self.assertEqual(b['crossing'][0,1],0.)
    self.assertLess(np.linalg.norm(a['junction'][0,1]-np.array([.5,.5])),1e-8)
    self.assertLess(float(signature(a)@signature(b)),.95)
if __name__=='__main__':unittest.main()
