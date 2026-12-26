import unittest,base64
import numpy as np
from handstroke.glyph_ownership import ownership_hypotheses

def unpack(e):
    h,w=e['mask_shape_px']
    return np.unpackbits(np.frombuffer(base64.b64decode(e['mask_packbits_base64']),dtype=np.uint8))[:h*w].reshape(h,w).astype(bool)

class GlyphOwnershipTests(unittest.TestCase):
    def test_detached_margin_preserved(self):
        m=np.zeros((40,40),bool);m[14:31,12:26]=1;m[0:3,25:30]=1
        r=ownership_hypotheses(m)
        c=next(z for z in r['candidates'] if z['id']=='margin_top')
        a=unpack(c['glyph_candidate']);b=unpack(c['other_or_uncertain_candidate'])
        self.assertTrue(np.array_equal(m,a|b));self.assertFalse((a&b).any())
        self.assertEqual(int(b.sum()),15);self.assertFalse(c['ownership_confirmed'])
        self.assertFalse(r['source_graph_modified'])
    def test_connected_edge_not_cut(self):
        m=np.zeros((40,40),bool);m[:25,14:19]=1;m[20:30,10:30]=1
        r=ownership_hypotheses(m)
        self.assertEqual([v['id'] for v in r['candidates']],['original'])
    def test_dot_at_edge_is_unconfirmed(self):
        m=np.zeros((40,40),bool);m[13:32,10:27]=1;m[0:4,18:22]=1
        r=ownership_hypotheses(m)
        self.assertTrue(any(v['id']!='original' for v in r['candidates']))
        self.assertTrue(all(not q['ownership_confirmed'] for q in r['candidates']))
        self.assertTrue(np.array_equal(unpack(r['candidates'][0]['glyph_candidate']),m))
    def test_budget(self):
        self.assertEqual(ownership_hypotheses(np.ones((5,5),bool),max_pixels=24)['status'],'review_budget')

class IntervalTests(unittest.TestCase):
    def test_touch_in_projection_not_component(self):
        from handstroke.glyph_ownership import component_interval_review
        m=np.zeros((20,10),bool);m[1:7,1:4]=1;m[7:14,6:9]=1
        q=component_interval_review(m,"vertical")
        self.assertEqual(q["boxes"],[[1,1,4,7],[6,7,9,14]])
        self.assertTrue(q["all_observed_ink_retained"])
        self.assertFalse(q["confirmed"])
        self.assertFalse(unpack(q["residual_source"]).any())
    def test_horizontal_overlap_group(self):
        from handstroke.glyph_ownership import component_interval_review
        m=np.zeros((20,20),bool);m[1:4,2:8]=1;m[10:13,5:11]=1
        q=component_interval_review(m,"horizontal")
        self.assertEqual(len(q["boxes"]),1)

class RankingTests(unittest.TestCase):
    def test_rank_preserves_original(self):
        from handstroke.glyph_ownership import rank_ownership_candidates
        m=np.zeros((30,30),bool);m[10:26,11:20]=1;m[0:2,25:29]=1
        q=ownership_hypotheses(m)
        calls=[]
        def scorer(mask):
            calls.append(mask.copy())
            return {"candidates":[{"char":"x","score":.1 if mask.shape[0]<=16 else .6}]}
        r=rank_ownership_candidates(q,scorer)
        self.assertEqual(r["ranking"][0]["id"],"margin_top")
        self.assertFalse(r["confirmed"])
        self.assertEqual(q["candidates"][0]["id"],"original")
        self.assertEqual(len(calls),2)
    def test_budget_never_becomes_winner(self):
        from handstroke.glyph_ownership import rank_ownership_candidates
        m=np.zeros((30,30),bool);m[10:26,11:20]=1
        r=rank_ownership_candidates(ownership_hypotheses(m),lambda _:{"status":"review_budget"})
        self.assertNotIn("review_score",r["ranking"][0])
