import unittest
import numpy as np
from handstroke.brush_fit import render,ordered_contact_review
from handstroke.brush_entry import entry_hypothesis,fit_horizontal_entry,paint,eligible_horizontal

class EntryTests(unittest.TestCase):
 def setUp(self):
    self.p=np.array([[x,20]for x in range(8,40)],float);self.r=np.full(len(self.p),3.)
    self.m,self.states=render(self.p,self.r,(45,50),'lag')
 def test_baseline_raster_reproduced(self):
    self.assertTrue(np.array_equal(paint(self.states,self.m.shape,'lag'),self.m))
 def test_independent_downward_entry_and_right_pull(self):
    p,frames=entry_hypothesis(self.states,True,.45,1.25,.85,-1)
    self.assertEqual([x['position_px']for x in p],self.p.tolist())
    self.assertTrue(all(x['position_px']is None and x['observed_position_px']is None and not x['used_for_observed_graph']for x in frames))
    self.assertFalse(frames[0]['ink_deposition_candidate'])
    self.assertGreater(frames[-1]['footprint_center_px'][1],frames[1]['footprint_center_px'][1])
    self.assertAlmostEqual(frames[1]['entry_paper_direction_rad'],np.pi/2)
    self.assertAlmostEqual(frames[1]['footprint_orientation_rad'],-np.pi/2)
    self.assertAlmostEqual(p[0]['tangent_orientation_rad'],0.)
    self.assertLess(abs(p[-1]['footprint_orientation_rad']),.1)
    self.assertGreater(frames[-1]['footprint_radius_px'],frames[1]['footprint_radius_px'])
    self.assertTrue(all(x['measured_force']is None and x['measured_time']is None for x in frames))
    self.assertEqual(frames[0]['relative_z_lowering_prior'],1.)
    self.assertEqual(frames[1]['relative_z_lowering_prior'],0.)
 def test_separate_endpoint_and_tip(self):
    p,fr=entry_hypothesis(self.states,True,.45,1.,1.,1)
    self.assertNotEqual(fr[-1]['rounded_head_px'],fr[-1]['tapered_tip_candidate_px'])
    self.assertEqual(p[0]['position_px'],self.p[0].tolist())
 def test_fit_actual_synthetic_entry(self):
    pts,frames=entry_hypothesis(self.states,True,.38,.93,.78,1)
    truth=paint(pts,self.m.shape,'lag',frames);z=fit_horizontal_entry(truth,self.states,'lag')
    self.assertTrue(z['selected']);self.assertGreater(z['start_fit']['iou'],z['aligned_baseline']['start_fit']['iou'])
    self.assertEqual([x['position_px']for x in z['points']],self.p.tolist());self.assertFalse(z['source_graph_modified'])
 def test_no_forced_entry_on_vertical_or_pen(self):
    p=self.p[:,::-1];m,z=render(p,self.r,(50,50),'lag')
    self.assertFalse(eligible_horizontal(z));self.assertFalse(fit_horizontal_entry(m,z,'lag')['selected'])
    self.assertFalse(fit_horizontal_entry(self.m,self.states,'edt')['selected'])
 def test_ordered_integration_identity_and_gap(self):
    m=np.zeros((30,45),bool);m[12,4:18]=1;m[12,21:34]=1
    xy=lambda x:dict(x_px=float(x),y_px=12.)
    a=[xy(x)for x in range(4,18)];b=[xy(x)for x in range(21,34)]
    r=dict(character='一',strokes=[dict(stroke_index=1,fragments=[a,b])])
    q=ordered_contact_review(m,r,mode='brush');z=next(x for x in q['models']if x['model']=='lag');fr=z['strokes'][0]['fragments']
    self.assertTrue(fr[0]['entry_review']['initial_diagonal']);self.assertFalse(fr[0]['entry_review']['terminal_diagonal_reverse_lift']);self.assertFalse(fr[1]['entry_review']['initial_diagonal']);self.assertTrue(fr[1]['entry_review']['terminal_diagonal_reverse_lift'])
    self.assertEqual([s['position_px']for s in fr[0]['points']],[[w['x_px'],w['y_px']]for w in a])
    self.assertEqual([s['position_px']for s in fr[1]['points']],[[w['x_px'],w['y_px']]for w in b])
    self.assertEqual(fr[0]['contact_after'],'same_stroke_gap_contact_unknown')
    self.assertIsNone(fr[0]['historical_lift_observed'])
    self.assertEqual(z['simulated_points'],len(a)+len(b))

 def test_dictionary_type_gate(self):
    from handstroke.brush_entry import dictionary_entry_types,horizontal_opening_type
    d=dictionary_entry_types('kanjivg.zip','天')
    self.assertTrue(horizontal_opening_type(d[1]));self.assertFalse(horizontal_opening_type(d[4]))
    self.assertFalse(horizontal_opening_type('㇔/㇏'))
 def test_diagonal_gesture_and_small_end_reverse_lift(self):
    from handstroke.brush_gesture import gesture_hypothesis,fit_horizontal_gesture
    pts,entry,end=gesture_hypothesis(self.states,True,True,.38,.78,1,.45,.65)
    self.assertEqual([z['position_px']for z in pts],self.p.tolist())
    self.assertAlmostEqual(entry[1]['entry_paper_direction_rad'],np.pi/4)
    self.assertAlmostEqual(entry[1]['footprint_orientation_rad'],np.pi/4)
    self.assertGreater(pts[3]['root_position_proxy_px'][0],pts[3]['contact_follower_proxy_px'][0])
    self.assertLess(end[1]['footprint_radius_px'],entry[-1]['footprint_radius_px'])
    self.assertLess(end[-1]['root_position_proxy_px'][0],end[1]['root_position_proxy_px'][0])
    self.assertGreater(end[-1]['relative_z_lowering_prior'],end[1]['relative_z_lowering_prior'])
    self.assertFalse(end[-1]['ink_deposition_candidate'])
    self.assertTrue(all(z['position_px']is None and not z['used_for_observed_graph'] for z in entry+end))
    truth=paint(pts,self.m.shape,'lag',entry+end);q=fit_horizontal_gesture(truth,self.states,'lag')
    self.assertGreater(q['score'],q['legacy_aligned']['score'])
    self.assertGreater(q['score'],q['previous_downward']['score'])
 def test_no_terminal_gesture_on_horizontal_fold(self):
    from handstroke.brush_gesture import fit_horizontal_gesture
    p=np.array([[x,10]for x in range(6,31)]+[[30,y]for y in range(11,30)],float)
    m,z=render(p,np.ones(len(p))*2,(40,40),'lag')
    q=fit_horizontal_gesture(m,z,'lag',initial=True,terminal=True)
    self.assertTrue(q['initial_diagonal']);self.assertFalse(q['terminal_diagonal_reverse_lift']);self.assertEqual(q['terminal_frames'],[])

 def test_gesture_timeline_and_distinct_contact_states(self):
    from handstroke.brush_gesture import gesture_hypothesis
    pts,entry,end=gesture_hypothesis(self.states,True,True)
    timeline=entry+pts+end
    times=[z['gesture_time_fraction']for z in timeline]
    self.assertEqual(times,sorted(times));self.assertEqual(times[0],0.);self.assertEqual(times[-1],1.)
    self.assertTrue(all(z['gesture_time_observed']is False and z['measured_time']is None for z in timeline))
    self.assertTrue(all(0<=z['relative_root_speed_prior']<=1 and 0<=z['relative_contact_load_proxy']<=1 for z in timeline))
    self.assertGreater(pts[5]['root_position_proxy_px'][0],pts[5]['bristle_tip_motion_proxy_px'][0])
    self.assertNotEqual(pts[5]['bristle_tip_motion_proxy_px'],pts[5]['tapered_tip_candidate_px'])
    self.assertNotEqual(pts[5]['footprint_center_px'],pts[5]['root_position_proxy_px'])
    self.assertEqual(end[-1]['relative_z_height_prior'],1.)
