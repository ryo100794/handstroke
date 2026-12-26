import unittest,sys
from pathlib import Path
import numpy as np
from handstroke.brush_fit import ordered_contact_review
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from replay_contact import states,raster_check,get_contact
from handstroke.brush_identification import identity_review
class ReplayTests(unittest.TestCase):
    def test_fragment_gap_and_origin(self):
        m=np.zeros((30,45),bool);m[12,4:18]=1;m[12,21:34]=1
        xy=lambda x:dict(x_px=float(x+20),y_px=52.)
        r=dict(character='一',strokes=[dict(stroke_index=1,fragments=[[xy(x)for x in range(4,18)],[xy(x)for x in range(21,34)]])])
        q=ordered_contact_review(m,r,mode='brush',origin=(20,40))
        z=next(x for x in q['models'] if x['model']=='lag')
        self.assertIn('gap',[s[2]for s in states(z)])
        self.assertTrue(raster_check(q,z)[1]['exact'])
        self.assertIs(get_contact({'glyphs':[{'contact_review':q}]}),q)
    def test_identity_review_abstains(self):
        a=[dict(char='土',score=.1),dict(char='士',score=.2)]
        b=a[::-1]
        self.assertEqual(identity_review(a,a)['candidate'],'土')
        self.assertIsNone(identity_review(a,b)['candidate'])
        self.assertIsNone(identity_review(a,a[:1])['candidate'])
        self.assertIsNone(identity_review(a,[dict(char='土',score=.1),dict(char='士',score=.11)])['candidate'])
        self.assertFalse(identity_review(a,a)['stroke_order_changed'])
