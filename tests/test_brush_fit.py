import numpy as np
from handstroke.brush_fit import render,metrics,contact_review,candidate_paths,fit_path_sets
from handstroke.jpstroke import thin,graph
from collections import Counter

def example():
    p=np.array([[x,20]for x in range(10,31)]+[[30,y]for y in range(21,35)],float)
    r=np.linspace(4,2,len(p));return p,r

import unittest
class BrushFitTests(unittest.TestCase):
    def test_static_speed_nonidentifiability(self):
        p,r=example();a,x=render(p,r,(50,50),'lag','taper',playback_speed=np.ones(len(p))*.25);b,y=render(p,r,(50,50),'lag','taper',playback_speed=np.linspace(.9,.2,len(p)))
        assert np.array_equal(a,b)
        assert x[0]['relative_speed_playback_prior']!=y[0]['relative_speed_playback_prior']
        assert all(z['measured_force'] is None and z['measured_speed'] is None and z['measured_shaft_tilt'] is None for z in x)

    def test_brush_ellipse_distinct(self):
        p,r=example();a,x=render(p,r,(50,50),'lag');b,y=render(p,r,(50,50),'edt')
        assert not np.array_equal(a,b)
        assert any(z['footprint_front_px']!=z['footprint_tail_px']for z in x)
        assert all(z['footprint_front_px']==z['footprint_tail_px']for z in y)
        assert any(abs(z['footprint_orientation_rad']-z['tangent_orientation_rad'])>.05 for z in x)

    def test_ink_graph_cross_and_gap_retained(self):
        m=np.zeros((40,40),bool);m[4:28,14:18]=1;m[13:17,4:28]=1;m[31:34,14:18]=1
        review=contact_review(m,mode='auto')
        assert review['classification_confirmed'] is False and review['all_edges_preserved']
        pts=np.array(review['observed_vertices_px'])
        assert np.all(m[pts[:,1],pts[:,0]])
        assert review['graph_edges']>0
        assert len(review['models'][3]['candidates'])>1
        for a in review['models']:
            es=Counter(tuple(sorted((x,y)))for s in a['strokes']for x,y in zip(s['vertex_ids'],s['vertex_ids'][1:]))
            assert set(es)==set(map(tuple,review['observed_edges'])) and max(es.values())==1
            assert a['fit_metrics']['overlap']+a['fit_metrics']['missing']==int(m.sum())
            assert all(not z['direction_confirmed'] for z in a['strokes'])

    def test_true_route_rank_changes(self):
        p=np.array([[x,15]for x in range(6,25)]+[[15,y]for y in range(6,25)if y!=15],float)
        n=19; center=9;cross=list(range(n,n+9))+[center]+list(range(n+9,len(p)))
        good=[list(range(n)),cross];bad=[list(range(10))+cross[10:],cross[:10]+list(range(10,n))]
        r=np.full(len(p),3.)
        m=np.zeros((32,32),bool)
        for q in good:m|=render(p[q],r[q],m.shape,'lag','taper')[0]
        fit,_=fit_path_sets(m,p,r,[('bent',bad),('straight',good)],'lag')
        assert fit['selected_candidate'] in ('straight','bent')
        assert len(fit['candidates'])==2 and all(x['fit_metrics']['source_pixels']==int(m.sum())for x in fit['candidates'])
        assert fit['candidates'][0]['score']>=fit['candidates'][1]['score']

    def test_budget_and_origin(self):
        m=np.zeros((21,21),bool);m[4:15,5:10]=1
        assert contact_review(m,max_pixels=100)['status']=='review_budget'
        r=contact_review(m,origin=(100,200),mode='pen')
        assert len(r['models'])==1 and r['models'][0]['model']=='edt'
        assert all(x>=100 and y>=200 for x,y in r['observed_vertices_px'])

    def test_single_candidate_bound(self):
        m=np.zeros((31,31),bool);m[4:25,13:18]=1;m[13:18,4:25]=1
        a=contact_review(m,mode='brush',max_candidates=1)
        assert all(len(x['candidates'])==1 for x in a['models'])
        assert all(s['position_px']!=None and s['footprint_center_px']!=None for x in a['models'] for q in x['strokes']for s in q['points'])

    def test_fixed_dictionary_motion_and_lifts(self):
        from handstroke.brush_fit import ordered_contact_review
        m=np.zeros((28,28),bool);m[8,4:15]=1;m[8,18:24]=1
        p=lambda x,y:dict(x_px=float(x+100),y_px=float(y+200))
        f1=[p(x,8)for x in range(13,4,-1)];f2=[p(x,8)for x in range(19,23)]
        r=dict(character='一',strokes=[dict(stroke_index=1,stroke_id='s1',status='split',gap_count=1,fragments=[f1,f2]),dict(stroke_index=2,status='missing',fragments=[])],unassigned_paths=[dict(points=[p(4,8)])])
        q=ordered_contact_review(m,r,(100,200),'brush')
        assert q['dictionary_direction_preserved'] and q['historical_order_observed'] is False
        for model in q['models']:
            assert model['simulated_points']==len(f1)+len(f2)
            assert [s['stroke_index']for s in model['strokes']]==[1,2]
            assert model['strokes'][1]['fragments']==[]
            frags=model['strokes'][0]['fragments']
            assert len(frags)==2
            for old,new in zip([f1,f2],frags):
                assert [p['position_px'] for p in new['points']]==[[p['x_px'],p['y_px']]for p in old]
                assert new['render_contact_reset_before']and new['render_contact_reset_after']and not new['direction_reversed'] and new['historical_lift_observed'] is None
                assert new['points'][0]['relative_playback_time_fraction']==0
                assert new['points'][-1]['relative_playback_time_fraction']==1
                assert all(z['measured_time'] is None for z in new['points'])
        assert q['source_unassigned_paths']==r['unassigned_paths']
        assert model['strokes'][0]['fragments'][0]['contact_after']=='same_stroke_gap_contact_unknown'
        assert model['strokes'][0]['fragments'][1]['contact_before']=='same_stroke_gap_contact_unknown'

    def test_invalid_motion_is_not_swept(self):
        from handstroke.brush_fit import ordered_contact_review
        m=np.zeros((20,20),bool);m[4:8,4:8]=1;m[4:8,12:16]=1
        r=dict(strokes=[dict(stroke_index=1,fragments=[[{'x_px':5.,'y_px':5.},{'x_px':13.,'y_px':5.}]])])
        q=ordered_contact_review(m,r,mode='brush')
        assert all(x['simulated_points']==0 and x['fit_metrics']['prediction_pixels']==0 for x in q['models'])

    def test_stop_press_and_gap_hypotheses(self):
        from handstroke.brush_fit import gap_contact_hypotheses
        p=np.array([[x,10]for x in range(5,26)],float);r=np.full(len(p),3.)
        _,stop=render(p,r,(40,40),'lag','stop_press')
        _,taper=render(p,r,(40,40),'lag','taper')
        assert stop[-1]['footprint_radius_px']>stop[len(stop)//2]['footprint_radius_px']
        assert stop[-1]['footprint_radius_px']>taper[-1]['footprint_radius_px']
        assert stop[-1]['relative_speed_playback_prior']<stop[len(stop)//2]['relative_speed_playback_prior']
        m=np.zeros((30,40),bool);m[10,3:15]=1;m[10,18:32]=1
        a=[dict(x_px=float(x),y_px=10.)for x in range(3,15)];b=[dict(x_px=float(x),y_px=10.)for x in range(18,32)]
        z=gap_contact_hypotheses(m,[a,b])[0]
        assert z['latent_continuation_points_px'] and z['latent_path_blank_fraction']>0
        assert not z['used_for_observed_graph'] and not z['used_for_ink_render_or_score']
        assert z['historical_contact_through_gap']is None and z['relative_gap_speed']is None
