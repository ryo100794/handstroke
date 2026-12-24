import unittest
import numpy as np
from handstroke.spatial_geometry import prepare,compare,local_matrix,PROFILES,coalesce,isolated_penalty
from handstroke.glyph_budget import GlyphLimits,WorkBudget,GlyphReview

def v(rows):
    return np.array([[x,y,dx,dy,np.hypot(dx,dy),int(i)] for i,(x,y,dx,dy) in enumerate(rows)])
def flip(a):
    b=a.copy();b[:,:2]+=a[:,2:4];b[:,2:4]*=-1;b[:,5]=99-np.arange(len(a));return b

class SpatialGeometry(unittest.TestCase):
    def test_axial_reversal_and_permutation(self):
        a=v([(0,.3,.7,0),(.3,0,0,.8),(.7,.6,.07,.09)])
        b=flip(a)[::-1];self.assertTrue(np.allclose(compare(prepare(a),prepare(b)),(0.,0.),atol=1e-10))
    def test_angle_length(self):
        def orient(L,theta):
            return v([(.5-.5*L*np.cos(theta),.5-.5*L*np.sin(theta),L*np.cos(theta),L*np.sin(theta))])
        a=prepare(orient(.6,0));b=prepare(orient(.6,.25))
        c=prepare(orient(.15,0));d=prepare(orient(.15,.25))
        self.assertGreater(local_matrix(a,b)[2][0,0],local_matrix(c,d)[2][0,0]*3.9)
        self.assertAlmostEqual(local_matrix(a,prepare(orient(.6,np.pi)))[2][0,0],0.,places=10)
    def test_dot_position(self):
        a=prepare(v([(.1,.1,.01,0)]));b=prepare(v([(.1,.1,0,.01)]));c=prepare(v([(.8,.8,0,.01)]))
        self.assertEqual(local_matrix(a,b)[2][0,0],0)
        self.assertGreater(compare(a,c)[0],compare(a,b)[0])
    def test_two_relative_displacements(self):
        a=prepare(v([(.1,.15,.5,0),(.1,.7,.5,0)]));b=prepare(v([(.1,.15,.5,0),(.1,.4,.5,0)]))
        self.assertGreater(compare(a,b)[1],.1)
    def test_crossing_vs_touching(self):
        a=prepare(v([(0,.5,1,0),(.5,0,0,1)]));b=prepare(v([(0,.5,1,0),(.5,.5,0,.5)]))
        self.assertGreater(a.crossing[0,1],.99)
        self.assertEqual(b.crossing[0,1],0.)
        self.assertGreater(b.contact[0,1],.99)
        self.assertGreater(compare(a,b)[1],0)
    def test_length_ratio(self):
        a=prepare(v([(.2,.2,.3,0),(0,.8,.9,0)]));b=prepare(v([(0,.2,.9,0),(.2,.8,.3,0)]))
        self.assertGreater(compare(a,b)[1],0)
    def test_missing_dot(self):
        a=prepare(v([(.1,0,0,.9),(.8,.3,.01,.01)]));b=prepare(v([(.1,0,0,.9)]))
        self.assertGreater(compare(a,b)[0],0.)
    def test_bounds(self):
        a=prepare(v([(0,.3,.7,0),(.3,0,0,.8)]));b=prepare(v([(.1,0,0,.9)]))
        for x in compare(a,b): self.assertTrue(0<=x<=1)
        self.assertEqual(sum(PROFILES['geometry']),1.)
    def test_collinear_fragments_same_support(self):
        whole=v([(.1,.5,.8,0)])
        split=v([(.1,.5,.4,0),(.5,.5,.4,0)])
        self.assertEqual(len(coalesce(split)),1)
        self.assertTrue(np.allclose(compare(prepare(whole),prepare(coalesce(split))),(0.,0.),atol=1e-10))
        self.assertTrue(np.allclose(coalesce(split),coalesce(flip(split)[::-1])))
    def test_parallel_short_and_long_not_joined(self):
        a=v([(.25,.2,.14,0),(.1,.28,.45,0),(.6,.6,.02,0)])
        self.assertEqual(len(coalesce(a)),3)
        # Even a collinear dot remains distinct, because its angle is ill-defined.
        a=v([(.1,.2,.45,0),(.56,.2,.02,0)])
        self.assertEqual(len(coalesce(a)),2)
    def test_crossing_not_joined(self):
        a=v([(.1,.5,.8,0),(.5,.1,0,.8)])
        self.assertEqual(len(coalesce(a)),2)
    def test_isolated_feature_is_position_sensitive(self):
        long=v([(.1,.1,.5,.5)]); a=prepare(v([(.1,.1,.5,.5),(.9,.1,.08,.02)]))
        self.assertGreater(isolated_penalty(a,prepare(long)),.2)
        self.assertAlmostEqual(isolated_penalty(a,a),0.,places=10)
        b=prepare(v([(.1,.1,.5,.5),(.85,.1,.07,.01)]))
        self.assertLess(isolated_penalty(a,b),isolated_penalty(a,prepare(long)))
    def test_cache_does_not_change_work_or_ranking(self):
        from handstroke.retrace_hypotheses import RetraceIndex
        from handstroke.vector_match import embedding
        from handstroke.combined_compare import separate
        vv=[v([(0.,0.,1.,0.)]).astype(np.float32),v([(0.,0.,0.,1.)]).astype(np.float32)]
        class Index:
            chars=['一','丨']
            features=np.stack([embedding(z) for z in vv for _ in (0,1)])
            def get(self,i,j):return vv[i]
        class Combined:
            idx=Index()
            features=np.stack([embedding(separate(z)) for z in vv for _ in (0,1)])
        model=RetraceIndex(Combined(),scoring='geometry_isolated')
        m=np.zeros((20,40),bool);m[9:12,2:38]=1
        a=model.query(m,budget=2,retrace_budget=0,shortlist=2,per_hypothesis=2,k=2)
        b=model.query(m,budget=2,retrace_budget=0,shortlist=2,per_hypothesis=2,k=2)
        self.assertEqual(a['candidates'],b['candidates'])
        self.assertEqual(a['work_counters'],b['work_counters'])
        self.assertLessEqual(model.shape_cache_bytes,32*1024*1024)
    def test_budget(self):
        w=WorkBudget(GlyphLimits(geometry_vectors=2,geometry_pair_cells=10,geometry_assignment_cube=20))
        for key,val in [('geometry_vectors',3),('geometry_pair_cells',11),('geometry_assignment_cube',21)]:
            with self.assertRaises(GlyphReview):w.check('geometry_rerank',key,val)
if __name__=='__main__':unittest.main()
