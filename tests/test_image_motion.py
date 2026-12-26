import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from handstroke.image_motion import run_image
from handstroke.motion_control import compile_control
from handstroke.brush_physics import pack
class ImageMotionReviewTest(unittest.TestCase):
 def test_pen_edt_mode_and_missing_drawing(self):
  src=np.zeros((7,7),bool);src[2:5,2:5]=True
  points=[dict(x_px=3.,y_px=3.,width_px=1.)]
  r=dict(character='一',strokes=[dict(stroke_index=1,fragments=[points]),dict(stroke_index=2,fragments=[])])
  c=dict(character='一',source=pack(src),origin_px=[0,0],models=[dict(model='edt',strokes=[])])
  q=compile_control(dict(reconstruction=r,contact=c),tool='pen')
  self.assertTrue(q['frames']);self.assertEqual(q['unresolved_fragments'][0]['stroke_index'],2)
  self.assertFalse(q['hardware_ready'])
 def test_no_implicit_auto_motion(self):
  with TemporaryDirectory()as tmp:
   f=Path(tmp)/'glyph.png';a=np.full((12,12),255,np.uint8);a[5:7,2:10]=0;Image.fromarray(a).save(f)
   with patch('handstroke.image_motion.Index.build')as idx,patch('handstroke.image_motion.CombinedIndex')as comb,patch('handstroke.image_motion.reconstruct_from_label')as rr:
    comb.return_value.query.return_value=([('一',.2,.9)],['一'],{})
    out=run_image(f,'archive','index','aspect','pen')
    self.assertEqual(out['status'],'recognition_review_only')
    self.assertEqual(out['recognition']['automatic_top1'],'一')
    self.assertFalse(out['recognition']['classification_confirmed']);rr.assert_not_called()
    self.assertEqual(out['source_input']['raw_threshold_ink'],out['source_input']['working_ink'])
 def test_force_label_and_auto_cannot_be_mixed(self):
  with self.assertRaises(ValueError):run_image('x','a','i','a','pen',label='一',candidate_review=True)
