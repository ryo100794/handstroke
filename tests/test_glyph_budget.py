import unittest,base64,hashlib
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from handstroke.glyph_budget import (GlyphLimits,DEFAULT_GLYPH_LIMITS,GlyphReview,WorkBudget,
    review_result,mask_evidence,coverage_report,attach_source_coordinates)
from handstroke.retrace_hypotheses import RetraceIndex,RetraceGraph,expansions,paths_to_nodes
from handstroke.segmentation import VectorScoreAdapter,segment_scored
from handstroke.jpstroke import segment
class FakeCombined:
    idx=None

class GuardTests(unittest.TestCase):
    def test_large_roi_rejected_before_graph(self):
        m=np.zeros((500,500),bool);m[0,0]=True
        with patch('handstroke.retrace_hypotheses.RetraceGraph',side_effect=AssertionError('graph ran')):
            with self.assertRaises(GlyphReview) as e:RetraceIndex(FakeCombined()).query(m)
        self.assertEqual(e.exception.details['stage'],'crop_preflight')
        self.assertEqual(e.exception.details['reason'],'crop_pixels')
    def test_graph_limit_before_candidates(self):
        m=np.zeros((50,50),bool);m[20,3:45]=True
        limits=replace(DEFAULT_GLYPH_LIMITS,skeleton_nodes=10)
        with patch.object(RetraceGraph,'candidates',side_effect=AssertionError('candidates ran')):
            with self.assertRaises(GlyphReview) as e:RetraceIndex(FakeCombined(),limits).query(m)
        self.assertEqual(e.exception.details['stage'],'graph_preflight')
        self.assertEqual(e.exception.details['reason'],'skeleton_nodes')
    def test_review_mask_roundtrip(self):
        m=np.array([[0,1,0],[1,1,0],[0,0,1]],bool)
        r=review_result(m,GlyphReview('test','unit',2,1))
        d=r['review'];bits=base64.b64decode(d['mask_packbits_base64'])
        np.testing.assert_array_equal(np.unpackbits(np.frombuffer(bits,dtype=np.uint8),count=m.size).reshape(m.shape),m)
        self.assertEqual(hashlib.sha256(b'3,3;'+bits).hexdigest(),d['mask_sha256'])
        self.assertEqual(r['candidates'],[]);self.assertIsNone(r['recognized_character'])
    def test_singleton_review_preserved_without_fake_score(self):
        m=np.zeros((16,100),bool);m[2:12,3:95]=True
        class R:
            n=0
            def query(self,m,k):
                self.n+=1
                raise GlyphReview('crop_preflight','crop_pixels',100,50)
        r=R();a=VectorScoreAdapter(r);b,d=segment_scored(m,a)
        self.assertEqual(b,[(3,2,95,12)])
        self.assertEqual(d[0]['alternatives'][0]['labels'],[None])
        self.assertIsNone(d[0]['groups'][0]['recognition_score'])
        q=a.query(m[2:12,3:95]);self.assertEqual(r.n,1)
        self.assertEqual(q['status'],'review_budget')
        report=coverage_report(m,[{**q,'bbox_px':b[0]}])
        self.assertEqual(report['review_ink_pixels'],int(m.sum()));self.assertEqual(report['uncovered_ink_pixels'],0)
    def test_rejected_merge_is_not_ranked(self):
        m=np.zeros((50,55),bool);m[4:42,4:10]=True;m[4:42,23:28]=True
        def score(c):
            if c.shape[1]>15:raise GlyphReview('graph_preflight','arcs',20,10)
            return .2,'し'
        b,d=segment_scored(m,score)
        self.assertEqual(len(b),2)
        self.assertTrue(any(x.get('status')=='review_budget' for x in d[0]['groups']))
        self.assertEqual(d[0]['alternatives'][0]['review_ink_pixels'],0)
    def test_wide_single_glyph_not_rejected_by_aspect(self):
        m=np.zeros((10,450),bool);m[3:7,5:445]=True
        w=WorkBudget();w.preflight(m);g=RetraceGraph(m);w.graph(g)
        self.assertGreater(m.shape[1]/m.shape[0],30)
        self.assertGreater(len(g.p),100)
    def test_graph_work_budget_stops_before_materialization(self):
        # T-shaped junction: branch attached to the middle of a straight path.
        m=np.zeros((30,31),bool);m[15,2:29]=True;m[3:16,15]=True
        g=RetraceGraph(m)
        from handstroke.junction_hypotheses import JunctionGraph
        base,_=JunctionGraph.candidates(g,4)
        found=False
        for h in base:
            paths=paths_to_nodes(g,h['paths']);groups=[[i] for i in range(len(paths))]
            w=WorkBudget(replace(DEFAULT_GLYPH_LIMITS,retrace_anchor_attempts=0))
            try:expansions(g,paths,groups,[],work=w)
            except GlyphReview as e:
                self.assertEqual(e.details['reason'],'retrace_anchor_attempts');self.assertNotIn('retrace_materialized_nodes',e.details['work_counters']);found=True;break
        self.assertTrue(found)
    def test_source_context_preserved_after_working_transform(self):
        m=np.zeros((12,14),bool);m[2:10,4:12]=True;work=m[2:7,4:8]
        r=review_result(work,GlyphReview('test','unit',2,1));r['bbox_px']=[4,2,8,7]
        attach_source_coordinates(r,m,[[1,0,0],[0,1,0]])
        self.assertEqual(r['source_bbox_px'],[4,2,8,7])
        self.assertTrue(r['source_review_mask']['same_as_working_mask'])
        r=review_result(work,GlyphReview('test','unit',2,1));r['bbox_px']=[4,2,8,7]
        attach_source_coordinates(r,m,[[1,0,-3],[0,1,0]])
        self.assertEqual(r['source_bbox_px'],[1,2,5,7])
        self.assertFalse(r['source_review_mask']['same_as_working_mask'])
        self.assertEqual(r['source_review_mask']['mask_ink_pixels'],5)
    def test_explicit_dark_ink_on_dark_paper(self):
        from handstroke.jpstroke import read_mask
        from PIL import Image
        import tempfile, pathlib
        a=np.full((50,60),110,np.uint8);a[12:37,20:25]=15
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'dark-paper.png';Image.fromarray(a).save(p)
            with self.assertRaisesRegex(ValueError,'excess foreground'):read_mask(p)
            _,m,_=read_mask(p,polarity='dark-ink')
            np.testing.assert_array_equal(m,a<100)
    def test_independent_ink_reconstruction_not_run_after_review(self):
        from handstroke.stroke import query
        m=np.ones((5,6),bool)
        d=review_result(m,GlyphReview('test','unit',2,1))
        class R:
            def query(self,*_,**__):raise GlyphReview('test','unit',2,1)
        class Ink:
            def query(self,*_,**__):raise AssertionError('independent ink lookup ran')
        for precomputed in (None,d):
            q=query(R(),Ink(),m,'unused',precomputed=precomputed)
            self.assertEqual(q['status'],'review_budget')
            self.assertFalse(q['candidates'])
    def test_coverage_distinguishes_overlap(self):
        m=np.ones((4,5),bool)
        r=coverage_report(m,[{'bbox_px':[0,0,3,4],'status':'candidate_ranked'},{'bbox_px':[2,0,5,4],'status':'review_budget'}])
        self.assertEqual(r['working_ink_pixels'],20);self.assertEqual(r['covered_ink_pixels'],20);self.assertEqual(r['overlap_query_and_review_ink_pixels'],4)
if __name__=='__main__':unittest.main()
