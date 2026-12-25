import unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from handstroke.historical_reference import HistoricalReference,describe,build_manifest

def shape(kind):
 m=np.zeros((40,40),bool)
 if kind=='h':m[18:21,5:35]=1
 elif kind=='v':m[5:35,18:21]=1
 else:m[8:32,18:21]=1;m[18:21,8:32]=1
 return m
class HistoricalReferenceTests(unittest.TestCase):
 def bank(self):
  return HistoricalReference([describe(shape('h')),describe(shape('v')),describe(shape('x'))],['一','丨','十'],['p1/a','p1/b','p2/c'])
 def test_distinct_shape_and_direction(self):
  b=self.bank();self.assertEqual(b.query(shape('h'))[0]['char'],'一');self.assertEqual(b.query(shape('v'))[0]['char'],'丨');self.assertEqual(b.query(shape('x'))[0]['char'],'十')
 def test_reference_exclusion_and_no_mutation(self):
  b=self.bank();m=shape('h');old=m.copy();self.assertNotIn('一',[r['char']for r in b.query(m,exclude_prefix='p1')]);self.assertTrue(np.array_equal(m,old))
 def test_extreme_aspect_and_point(self):
  a=describe(shape('h'));self.assertIsNotNone(a);self.assertTrue(np.array_equal(a['iso_sk'],a['aff_sk']))
  m=np.zeros((8,8),bool);m[2:4,2:4]=1;q=describe(m);self.assertIsNotNone(q);self.assertAlmostEqual(float(q['iso_sk'].sum()),1.0)
 def test_save_load_exact(self):
  b=self.bank()
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'ref.npz';b.save(p);self.assertEqual(b.query(shape('h')),HistoricalReference.from_npz(p).query(shape('h')))
 def test_invalid_label_and_empty(self):
  with self.assertRaises(ValueError):HistoricalReference([describe(shape('h'))],['two'],['id'])
  self.assertEqual(self.bank().query(np.zeros((40,40),bool)),[])
 def test_manifest_builder(self):
  import json
  with tempfile.TemporaryDirectory()as d:
   p=Path(d);Image.fromarray(np.where(shape('h'),0,255).astype(np.uint8)).save(p/'glyph.png');(p/'manifest.json').write_text(json.dumps(dict(records=[dict(image='glyph.png',box=[0,0,40,40],label='一',reference_id='example/a')])));r=build_manifest(p/'manifest.json',p/'bank.npz');self.assertEqual(r['reference_count'],1);self.assertEqual(HistoricalReference.from_npz(p/'bank.npz').query(shape('h'))[0]['char'],'一')
