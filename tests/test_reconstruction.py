import unittest
from unittest.mock import patch
import numpy as np
from handstroke.jpstroke import thin,graph
from handstroke.reconstruction import reconstruct_from_label,ordered_templates
from handstroke.stroke import mask_paths,query

class ReconstructionTest(unittest.TestCase):
    def verify(self,m,r,offset=(0,0)):
        sk=thin(np.pad(m,1));p,rows,cols,_,_=graph(sk)
        edges={(tuple(p[i]-1),tuple(p[j]-1)) for i,j in zip(rows,cols)}
        for s in r['strokes']:
            for frag in s['fragments']:
                xy=[(a['x_px']-offset[0],a['y_px']-offset[1]) for a in frag]
                for x,y in xy:self.assertTrue(sk[int(y)+1,int(x)+1])
                for a,b in zip(xy,xy[1:]):self.assertIn((a,b),edges)
                for a in frag:self.assertTrue(.02<=a['pressure_est']<=1)
                self.assertTrue(all(a['time_s_est']<=b['time_s_est'] for a,b in zip(frag,frag[1:])))
    def test_closed_loop_to_three(self):
        m=np.zeros((60,60),bool);m[10,10:50]=m[49,10:50]=True;m[10:50,10]=m[10:50,49]=True
        r=reconstruct_from_label(m,'口','kanjivg.zip',(100,200))
        self.assertEqual(r['dictionary_strokes'],3)
        self.assertEqual(r['supported_strokes'],3)
        self.assertEqual([s['stroke_index'] for s in r['strokes']],[1,2,3])
        self.assertGreater(r['skeleton_coverage'],.80)
        self.verify(m,r,(100,200))
    def test_crossing(self):
        m=mask_paths(ordered_templates('kanjivg.zip','十'))
        r=reconstruct_from_label(m,'十','kanjivg.zip')
        self.assertEqual(r['supported_strokes'],2);self.verify(m,r)
        for s in r['strokes']:self.assertEqual(s['gap_count'],0)
    def test_broken_stroke_never_fabricated(self):
        m=np.zeros((64,64),bool);m[31,5:24]=True;m[31,40:59]=True
        r=reconstruct_from_label(m,'一','kanjivg.zip')
        self.verify(m,r)
        self.assertEqual(r['status'],'review')
        self.assertTrue(r['strokes'][0]['gap_count']>0 or r['strokes'][0]['status']=='review_missing')
    def test_dictionary_stroke_sequence(self):
        for c,n in [('日',4),('区',4)]:
            m=mask_paths(ordered_templates('kanjivg.zip',c))
            r=reconstruct_from_label(m,c,'kanjivg.zip')
            self.assertEqual(r['supported_strokes'],n);self.verify(m,r)
            self.assertEqual([s['stroke_index'] for s in r['strokes']],list(range(1,n+1)))
    def test_retrieval_hypotheses_not_an_input(self):
        m=mask_paths(ordered_templates('kanjivg.zip','口'))
        first=reconstruct_from_label(m,'口','kanjivg.zip')
        with patch('handstroke.stroke.walk_rank',side_effect=AssertionError('search paths used')):
            second=reconstruct_from_label(m,'口','kanjivg.zip')
        self.assertEqual(first,second)
if __name__=='__main__':unittest.main()
