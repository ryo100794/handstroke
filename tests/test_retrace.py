import unittest
from PIL import Image, ImageDraw
from handstroke.retrace_hypotheses import *
from test_junction import draw_shape

def raster_paths(paths,r):
    im=Image.new('L',(33,33));d=ImageDraw.Draw(im)
    for p in paths:d.line(p,fill=255,width=2*r+1)
    return np.asarray(im)>0

class TestRetrace(unittest.TestCase):
    def test_identical_ink_t(self):
        W,J,E,N=(5,16),(16,16),(27,16),(16,11)
        for radius in (0,1,2):
            a=raster_paths([[W,J,N,J,E]],radius)
            b=raster_paths([[W,J,E],[J,N]],radius)
            self.assertTrue(np.array_equal(a,b))
            g=RetraceGraph(a);hs,_=g.candidates()
            self.assertTrue(any(len(h['paths'])==2 for h in hs))
            one=[h for h in hs if len(h['paths'])==1 and h.get('retraces')]
            self.assertTrue(one)
            self.assertTrue(any(h['coverage']['repeated_external_edges']>0 for h in one))
            self.assertTrue(all(h['coverage']['branch_edges']==len(g.branch_edges) for h in one))
    def test_preserves_old(self):
        for k in ('plus','x','t','double','ring','dot','bent'):
            m=draw_shape(k);g=RetraceGraph(m);h,_=g.candidates()
            prev,_=JunctionGraph(m).candidates()
            self.assertEqual(len(prev),len([x for x in h if x['id'].startswith('j')]))
            for a,b in zip(prev,h):
                self.assertEqual(a['id'],b['id'])
                self.assertEqual(a['geometry_cost'],b['geometry_cost'])
                self.assertEqual(canonical_walk(paths_to_nodes(g,a['paths'])),canonical_walk(paths_to_nodes(g,b['paths'])))
    def test_no_new_ink_and_bounded(self):
        for k in ('plus','x','t','double','ring','dot','bent'):
            m=draw_shape(k);g=RetraceGraph(m);rows,_=g.candidates(retrace_budget=5)
            self.assertLessEqual(len([h for h in rows if h['id'].startswith('r')]),5)
            for h in rows:
                if not h.get('retraces'):continue
                ids=paths_to_nodes(g,h['paths']);cov=coverage(g,ids)
                self.assertEqual(cov,h['coverage'])
                self.assertLessEqual(cov['max_edge_visits'],3)
                self.assertEqual(set(h['ink_vectors'][:,5]),set(range(len(ids))))
                self.assertTrue(all(g.mask[int(p[1]),int(p[0])] for path in h['paths'] for p in path))
                self.assertEqual(sum(len(q) for q in h['arc_ids']),len(g.arcs))
    def test_ink_not_double_counted(self):
        g=RetraceGraph(draw_shape('t'));rows,_=g.candidates()
        for h in rows:
            if not h.get('retraces'):continue
            src=next(z for z in rows if z['id']==h['base_hypothesis'])
            old=vectors(src['paths'])
            np.testing.assert_allclose(h['ink_vectors'][:,:5],old[:,:5])
            self.assertLessEqual(len(set(h['ink_vectors'][:,5])),len(set(old[:,5])))
    def test_no_disconnected_join(self):
        m=raster_paths([[(2,4),(8,4)],[(20,18),(28,18)]],0)
        g=RetraceGraph(m);rows,_=g.candidates();self.assertEqual(len(rows),1)
        self.assertEqual(len(rows[0]['paths']),2)
    def test_disable(self):
        g=RetraceGraph(draw_shape('t'));rows,_=g.candidates(retrace_budget=0)
        self.assertFalse(any(h.get('retraces') for h in rows))
    def test_deterministic(self):
        m=draw_shape('double');a=RetraceGraph(m);b=RetraceGraph(m);p,_=a.candidates();q,_=b.candidates()
        self.assertEqual([canonical_walk(paths_to_nodes(a,h['paths'])) for h in p],[canonical_walk(paths_to_nodes(b,h['paths'])) for h in q])
    def test_dictionary_order_serializable(self):
        import tempfile
        from unittest.mock import patch
        m=draw_shape('t');g=RetraceGraph(m);g.input_mask=m
        h=next(h for h in g.candidates()[0] if h.get('retraces') and len(h['paths'])==1)
        with patch('handstroke.retrace_hypotheses.load_templates',return_value={'仮':h['paths']}):
            a=order_trajectory(g,h['paths'],'仮','unused')
            self.assertEqual(a['status'],'provisional_dictionary_order')
            json.dumps(a)
            self.assertTrue(a['ordered_vectors']['segments'])
            self.assertEqual(len(a['strokes']),1)
    def test_separate_stroke_count_ranking(self):
        from test_retrace import raster_paths
        W,J,E,N=(5,16),(16,16),(27,16),(16,11)
        g=RetraceGraph(raster_paths([[W,J,N,J,E]],1));rows,_=g.candidates()
        base=next(q for q in rows if len(q['paths'])==2);rt=next(q for q in rows if q.get('retraces') and len(q['paths'])==1)
        a=labeled_points(vectors(base['paths']));b=labeled_points(rt['ink_vectors']);d=cdist(a[0],b[0])
        # Matched synthetic one-stroke template grouping only.
        v1=.025*(base['geometry_cost']+group_cost(a,b,d));v2=.025*(rt['geometry_cost']+group_cost(b,b,cdist(b[0],b[0])))
        self.assertLess(trajectory_score(v2,1,1)[0],trajectory_score(v1,2,1)[0])
        self.assertLess(trajectory_score(v1,2,2)[0],trajectory_score(v2,1,2)[0])
    def test_pressure_speed(self):
        m=draw_shape('t');g=RetraceGraph(m);g.input_mask=m
        h=next(h for h in g.candidates()[0] if len(h['paths'])==1 and h.get('retraces'))
        xy=h['paths'][0];edt=ndi.distance_transform_edt(np.pad(m,2));pts,_=stroke_points([np.arange(len(xy))],xy,edt,(0,0),1,10,140)
        q=pts[0];self.assertLess(q[0]['speed_px_s_est'],max(x['speed_px_s_est'] for x in q))
        self.assertLess(q[-1]['speed_px_s_est'],max(x['speed_px_s_est'] for x in q))
        self.assertTrue(all(a['time_s_est']<=b['time_s_est'] for a,b in zip(q,q[1:])))
        self.assertTrue(all(.02<=q0['pressure_est']<=1 for q0 in q))
if __name__=='__main__':unittest.main()
