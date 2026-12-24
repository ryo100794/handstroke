import unittest,tempfile
import numpy as np
from handstroke.coarse_geometry import features,GeometryIndex,diverse_candidates
from handstroke.column_border import clean_column
from handstroke.vector_match import embedding
from handstroke.combined_compare import separate
from handstroke.retrace_hypotheses import RetraceIndex
from handstroke.glyph_budget import GlyphReview,DEFAULT_GLYPH_LIMITS
from dataclasses import replace

def vec(rows):
 return np.asarray([[x,y,dx,dy,np.hypot(dx,dy),i]for i,(x,y,dx,dy)in enumerate(rows)],np.float32)
def reverse(v):
 v=v.copy();v[:,:2]+=v[:,2:4];v[:,2:4]*=-1;return v[::-1]
class TestCoarse(unittest.TestCase):
 def test_reverse_and_order_invariant(self):
  a=vec([(.1,.2,.7,0),(.4,.1,0,.8),(.8,.6,.04,.02)])
  for x,y in zip(features(a),features(reverse(a))):np.testing.assert_allclose(x,y,atol=1e-6)
 def test_collinear_fragment_invariance(self):
  a=vec([(.1,.2,.7,0),(.4,.1,0,.8)]);b=vec([(.1,.2,.35,0),(.45,.2,.35,0),(.4,.1,0,.8)])
  for x,y in zip(features(a),features(b)):np.testing.assert_allclose(x,y,atol=1e-6)
 def test_relation_and_long_axes_differ(self):
  a=vec([(.1,.2,.7,0),(.4,.3,0,.6)]);b=vec([(.1,.2,.7,0),(.4,.3,.6,0)]);c=vec([(.1,.2,.7,0),(.4,.6,0,.6)])
  ax,rel=features(a);bx,br=features(b);cx,cr=features(c)
  self.assertLess(float(ax@bx),.99);self.assertLess(float(rel@cr),.99)
 def test_dot_and_single_vector(self):
  a,r=features(vec([(.5,.3,0,0)]));self.assertTrue(np.isfinite(a).all());self.assertEqual(float(np.linalg.norm(r)),0.)
 def test_different_axes_not_coalesced(self):
  a=vec([(.2,.2,.6,0),(.2,.24,.6,0)]);b=vec([(.2,.2,.6,0)])
  ax,r=features(a);_,q=features(b);self.assertGreater(float(np.linalg.norm(r)),.99);self.assertEqual(float(np.linalg.norm(q)),0.)
 def test_border_multiline_only(self):
  m=np.zeros((400,80),bool);m[:,1:3]=1;m[20:80,25:40]=1;m[150:200,25:40]=1
  z,r=clean_column(m);self.assertEqual(r['removed_ink'],800);np.testing.assert_array_equal(z[:,10:],m[:,10:]);self.assertEqual(clean_column(m[:80])[1]['removed_ink'],0)
 def test_attached_border_preserved(self):
  m=np.zeros((400,80),bool);m[:,1:3]=1;m[100:140,1:40]=1
  z,r=clean_column(m);np.testing.assert_array_equal(z,m)
 def test_geometry_index_reload(self):
  v=[vec([(0,0,1,0)]),vec([(0,0,0,1)])]
  class I:
   chars=['一','丨'];archive_sha='fake';features=np.stack([embedding(x)for x in v for _ in (0,1)])
   def get(self,i,j):return v[i]
  with tempfile.TemporaryDirectory()as t:
   a=GeometryIndex(I(),t+'/i.npz');b=GeometryIndex(I(),t+'/i.npz')
   np.testing.assert_array_equal(a.axis,b.axis);np.testing.assert_array_equal(a.relation,b.relation)
 def test_diverse_budget_and_old_half(self):
  old=np.linspace(1,0,100);axis=old[::-1];rel=np.roll(old,30);result=diverse_candidates(old,axis,rel,40)
  self.assertEqual(len(result),40);self.assertEqual(len(set(result)),40);self.assertTrue(set(range(20)).issubset(set(result)));self.assertIn(99,result);np.testing.assert_array_equal(result,diverse_candidates(old,axis,rel,40))
 def test_actual_retrieval_with_fake_dictionary(self):
  v=[vec([(0,0,1,0)]),vec([(0,0,0,1)])]
  class I:
   chars=['一','丨'];archive_sha='fake';features=np.stack([embedding(x)for x in v for _ in (0,1)])
   def get(self,i,j):return v[i]
  class C:
   idx=I();features=np.stack([embedding(separate(x))for x in v for _ in (0,1)])
  m=np.zeros((20,40),bool);m[9:12,2:38]=1
  r=RetraceIndex(C(),retrieval='relational').query(m,budget=2,retrace_budget=0,shortlist=2,per_hypothesis=2,k=2)
  self.assertEqual(r['candidates'][0]['char'],'一')
  with self.assertRaises(GlyphReview):RetraceIndex(C(),limits=replace(DEFAULT_GLYPH_LIMITS,geometry_vectors=0),retrieval='relational').query(m,budget=2,retrace_budget=0,shortlist=2,per_hypothesis=2,k=2)
if __name__=='__main__':unittest.main()
