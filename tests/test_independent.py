import unittest
import numpy as np
from handstroke.stroke import fuse,mask_normal,mask_paths,pairs_cost,walk_rank
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_independent import oracle_error,parse_tdic,raster,choose
class V05(unittest.TestCase):
 def test_fusion_reproducible(self):
  old=[dict(char='口'),dict(char='日'),dict(char='田')]
  new=[dict(char='日'),dict(char='田'),dict(char='口')]
  self.assertEqual(fuse(old,new,0)[0]['char'],'口')
  self.assertEqual(fuse(old,new,1)[0]['char'],'日')
  self.assertEqual(fuse(old,new,.5),fuse(old,new,.5))
 def test_direction_cost(self):
  a=np.array([[0.,0.],[5.,1.],[9.,4.]])
  f,r=pairs_cost([a],[a[::-1]])
  self.assertLess(r[0,0],1e-10);self.assertGreater(f[0,0],.3)
 def test_exact_oracle(self):
  a=np.array([[0.,0.],[2.,3.]])
  b=np.array([[3.,7.],[4.,5.]])
  self.assertAlmostEqual(oracle_error([b[::-1],a],[a,b]),0)
  self.assertIsNone(oracle_error([a],[a,b]))
 def test_same_raster_different_time(self):
  x=np.arange(0,33,8,dtype=float);p=np.column_stack([x,np.zeros(5)])
  uniform=np.array([0,10,20,30,40]);variable=np.array([0,4,20,36,40])
  a=mask_paths([p]);b=mask_paths([p])
  self.assertTrue(np.array_equal(a,b))
  self.assertTrue(np.allclose(np.diff(x)/np.diff(uniform)*1000,[800]*4))
  self.assertTrue(np.allclose(np.diff(x)/np.diff(variable)*1000,[2000,500,500,2000]))
 def test_raster_is_label_blind(self):
  p=[np.array([[1.,2.],[20.,30.]])];a,truth,_=raster(p,3)
  self.assertEqual(a.shape,(80,80));self.assertEqual(len(truth),1);self.assertTrue(mask_normal(a).any())
 def test_pinned_dataset(self):
  d=parse_tdic('independent_data/all.tdic');self.assertEqual(len(d['あ']),3);self.assertGreater(len(d),1000)
if __name__=='__main__':unittest.main()
