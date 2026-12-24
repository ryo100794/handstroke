import unittest
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw
from handstroke.page_preprocess import clean_page,panel_line_bounds
from handstroke.segmentation import segment_scored

def framed(touch=False):
    im=Image.new('L',(420,440));d=ImageDraw.Draw(im)
    # Three separated rows and two columns; use geometric ink, not any
    # dictionary model, to isolate the preprocessor tests.
    for y in (90,190,290):
        for x in (90,250):
            d.line((x,y,x+40,y+35),fill=255,width=12)
            d.line((x+10,y+65,x+60,y+55),fill=255,width=10)
    pen=np.asarray(im)>0
    d.rectangle((35,35,385,405),outline=255,width=3)
    if touch:
        d.line((35,150,104,172),fill=255,width=10)
    return np.asarray(im)>0,pen

class PagePreprocessTest(unittest.TestCase):
    def test_frame_removal_preserves_detached_pen(self):
        mask,pen=framed();out,meta=clean_page(mask)
        self.assertEqual(meta['status'],'removed');self.assertEqual(len(meta['frames']),1)
        self.assertTrue(np.all(out[pen]));self.assertTrue(np.array_equal(out,pen))
        self.assertTrue(np.all(mask[out]))
    def test_contact_retains_interior(self):
        mask,pen=framed(True);out,meta=clean_page(mask)
        self.assertEqual(meta['status'],'removed_with_contact_review')
        self.assertTrue(np.all(out[pen]));self.assertTrue(out[170,100]);self.assertFalse(out[100,35])
    def test_unframed_and_single_character(self):
        for mode in ('raw','mouth','country'):
            im=Image.new('L',(200,200));d=ImageDraw.Draw(im)
            if mode!='raw':d.rectangle((20,20,180,180),outline=255,width=6)
            if mode!='mouth':d.line((55,65,140,140),fill=255,width=6)
            m=np.asarray(im)>0;o,v=clean_page(m)
            self.assertTrue(np.array_equal(m,o));self.assertEqual(v['status'],'unframed_or_ambiguous')
    def test_open_frame_does_not_clip(self):
        m,p=framed();m=m.copy();m[:50,190:230]=False
        o,v=clean_page(m);self.assertTrue(np.array_equal(m,o))
    def test_valley_partition_does_not_drop_pixels(self):
        m,p=framed();out,meta=clean_page(m)
        # bridge two columns with a single quiet thin ink trace, but preserve
        # the original pixels and surface the possible cross-boundary contact.
        out[170,120:290]=True
        bounds,info=panel_line_bounds(out,'vertical')
        keep=np.zeros_like(out)
        for lo,hi in bounds:keep[:,lo:hi]=out[:,lo:hi]
        self.assertTrue(np.array_equal(keep,out))
        self.assertGreaterEqual(len(bounds),2)
        self.assertTrue(info['cuts'])
        with self.assertRaisesRegex(ValueError,'discard observed ink'):
            segment_scored(out,lambda v:(.1,'甲'),'vertical',line_bounds=[bounds[0]])
    def test_skew_map(self):
        m,p=framed();m=ndi.rotate(m,-2,reshape=False,order=0,prefilter=False)
        out,meta=clean_page(m,True)
        self.assertEqual(meta['status'],'removed')
        self.assertAlmostEqual(meta['rotation_deg'],2,delta=.4)
        mat=np.array(meta['working_to_source']);self.assertEqual(mat.shape,(2,3))
        np.testing.assert_allclose(mat[:,:2]@mat[:,:2].T,np.eye(2),atol=1e-8)
        # Source map center remains fixed.
        center=np.array([(m.shape[1]-1)/2,(m.shape[0]-1)/2,1])
        np.testing.assert_allclose(mat@center,center[:2],atol=1e-6)

if __name__=='__main__':unittest.main()
