import unittest
import numpy as np
from handstroke.segmentation import segment_scored,VectorScoreAdapter
from handstroke.jpstroke import segment
def example():
    m=np.zeros((60,64),bool);m[8:52,7:13]=True;m[8:52,29:35]=True
    return m
class Segmentation(unittest.TestCase):
    def test_merge_supported(self):
        m=example()
        def score(c):return (.20,'い') if c.shape[1]>15 else (.34,'し')
        b,d=segment_scored(m,score)
        self.assertEqual(b,[(7,8,35,52)])
        self.assertEqual(len(d[0]['alternatives']),2)
        self.assertEqual(len(d[0]['alternatives'][1]['boxes']),2)
    def test_no_false_merge_when_both_credible(self):
        m=example()
        def score(c):return (.42,'い') if c.shape[1]>15 else (.18,'し')
        b,d=segment_scored(m,score)
        self.assertEqual(b,[(7,8,13,52),(29,8,35,52)])
    def test_gap_guard(self):
        m=np.zeros((40,100),bool);m[:,5:10]=1;m[:,70:75]=1
        b,d=segment_scored(m,lambda c:(0.1,'一'))
        self.assertEqual(len(b),2)
        self.assertEqual(len(d[0]['groups']),2)
    def test_explicit_box_no_changed_count(self):
        self.assertEqual(segment(example(),boxes=[[0,0,20,60],[20,0,64,60]]),[(7,8,13,52),(29,8,35,52)])
    def test_vertical(self):
        b,d=segment_scored(example().T,lambda c:(.20,'い') if c.shape[0]>15 else (.34,'し'),'vertical')
        self.assertEqual(b,[(8,7,52,35)])
    def test_cache_independent_inputs(self):
        class R:
            n=0
            def query(self,m,k):
                self.n+=1;return {'candidates':[{'char':'口','score':.1}],'hypotheses':[]}
        r=R();s=VectorScoreAdapter(r);m=example()
        self.assertEqual(s(m),(.1,'口'));self.assertEqual(s(m.copy()),(.1,'口'));self.assertEqual(r.n,1)
if __name__=='__main__':unittest.main()
