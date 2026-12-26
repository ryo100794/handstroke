import unittest
import numpy as np
from handstroke.alignment_rank import forward,inverse,support,compare,observed_skeleton,fit,rank,FEATURE_NAMES
from scipy import ndimage as ndi
class AlignmentRankTest(unittest.TestCase):
 def test_piecewise_warp_inverse(self):
    P=np.random.default_rng(1).uniform(-20,20,(45,2));t=np.array([[.84,1.16,2,-2,3,-3],[1.16,.84,-2,2,-3,3]])
    for i in range(2):np.testing.assert_allclose(inverse(forward(P,t[i:i+1])[0],t[i:i+1])[0],P,atol=1e-10)
 def test_gap_never_invented(self):
    m=np.zeros((48,48),bool);m[25,3:15]=1;m[25,32:45]=1
    z=observed_skeleton(m);self.assertEqual(ndi.label(z)[1],2)
 def test_missing_and_extra_directions(self):
    a=np.zeros((48,48),bool);a[12,5:42]=1;b=a.copy();b[35,5:42]=1
    q,qd=support(a);r,rd=support(b);c=compare(q,qd,r,rd);self.assertGreater(c['warped_missing'],c['warped_extra'])
    c=compare(r,rd,q,qd);self.assertGreater(c['warped_extra'],c['warped_missing'])
 def test_learning_is_nonnegative_and_label_free_at_inference(self):
    good={'char':'甲',**{k:.1 for k in FEATURE_NAMES}};bad={'char':'乙',**{k:.8 for k in FEATURE_NAMES}}
    model=fit([{'label':'甲','candidates':[good,bad]}]*3)
    self.assertTrue(all(x>=0 for x in model['weights']))
    self.assertEqual(rank([bad,good],model)[0]['char'],'甲')
if __name__=='__main__':unittest.main()
