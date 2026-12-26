"""User-supplied horizontal brush gesture: diagonal contact, delayed tip,
right pull, small diagonal end shaping and opposite-direction lift.

All contact/root/tip/force/speed/z states are simulation priors. Observed
matched points and their order are invariant. No latent frames become
observed ink or graph edges.
"""
from copy import deepcopy
import numpy as np
from scipy.ndimage import distance_transform_edt
from .brush_entry import entry_hypothesis,fit_horizontal_entry,eligible_horizontal,paint,_metrics,_unit

def _axes(z):
    a=z['footprint_orientation_rad'];return np.array([np.cos(a),np.sin(a)])

def update_tip(z):
    c=np.asarray(z['footprint_center_px']);u=_axes(z)
    z['rounded_head_px']=(c+u*z['footprint_front_px']).tolist()
    z['tapered_tip_candidate_px']=(c-u*z['footprint_tail_px']).tolist()
    z['bristle_tip_candidate_px']=list(z.get('contact_follower_proxy_px',z['footprint_center_px']))
    z['bristle_tip_motion_proxy_px']=list(z['bristle_tip_candidate_px'])
    z['physical_tip_observed']=False

def horizontal_ending(states):
    if len(states)<3:return False
    p=np.asarray([s['position_px']for s in states]);a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    j=max(0,min(len(p)-3,int(np.searchsorted(a,max(0.,a[-1]-4.)))))
    d=p[-1]-p[j]
    return a[-1]-a[j]>=2 and d[0]/max(1e-9,np.linalg.norm(d))>.65

def gesture_hypothesis(states,initial=True,terminal=True,span=.4,width=.85,polarity=1,lag_ratio=.45,end_ratio=.65,initial_press_radius_hint=None):
    if not states:return [],[],[]
    p=np.array([s['position_px']for s in states],float);r0=max(.5,float(states[0]['footprint_radius_px']));arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if initial:pts,entry=entry_hypothesis(states,True,span,1.0,width,polarity,np.pi/4.)
    else:pts=deepcopy(states);entry=[]
    press_r=float(initial_press_radius_hint)if initial_press_radius_hint is not None and not initial else r0*width;axis=np.array([1.,1.])/np.sqrt(2)
    # Root position proxy follows the matched motion; contact follower lags in
    # arc length, independent of the teardrop axis and of physical time.
    follower=p[0].copy()
    for i,z in enumerate(pts):
        if i:
            alpha=-np.expm1(-(arc[i]-arc[i-1])/max(.2,r0*lag_ratio))
            follower+=(p[i]-follower)*alpha
        z['root_position_proxy_px']=p[i].tolist();z['contact_follower_proxy_px']=follower.tolist();z['contact_lag_px']=(follower-p[i]).tolist()
        z['footprint_center_px']=(np.asarray(z['footprint_center_px'])+(follower-p[i])*.55).tolist()
        z['relative_z_lowering_prior']=0.;z['gesture_phase']='horizontal_pull';z['entry_paper_direction_rad']=np.pi/4 if initial else None
        z['measured_root_position']=None;z['measured_tip_position']=None;z['measured_z']=None
        update_tip(z)
    for z in entry:
        c=np.asarray(z['footprint_center_px']);z['root_position_proxy_px']=(c+axis*r0*.20).tolist();z['contact_follower_proxy_px']=c.tolist()
        z['gesture_phase']=z['entry_phase'];z['measured_root_position']=None;z['measured_tip_position']=None;z['measured_z']=None;update_tip(z)
    # End-shaping only on a horizontal terminal guide. It is an independent
    # virtual contact motion, smaller than initial press, then reverse lift.
    ending=[]
    if terminal:
        end=p[-1];terminal_r=max(.18,min(press_r*end_ratio,states[-1]['footprint_radius_px']*.85))
        travel_direction=_unit(p[-1]-p[max(0,len(p)-5)])
        if np.linalg.norm(travel_direction)<.5:travel_direction=np.array([1.,0.])
        # Explicit return/shape phase: first centre upper-left of end;
        # then move diagonally to end. Release moves opposite actual pull.
        for i,(phase,c,rad,zrel,load,deposit) in enumerate((
          ('end_prepare_upper_left',end-axis*terminal_r*.55,terminal_r*.65,0.,.42,True),
          ('end_small_diagonal_press',end,terminal_r,0.,1.,True),
          ('reverse_light_contact',end-travel_direction*terminal_r*.22,terminal_r*.32,.15,.10,True),
          ('reverse_lift',end-travel_direction*terminal_r*.55,0.04,1.,0.,False))):
            z=deepcopy(pts[-1]);z['position_px']=None;z['observed_position_px']=None;z['simulated_terminal_only']=True;z['used_for_observed_graph']=False
            z['footprint_center_px']=c.tolist();z['root_position_proxy_px']=(c + (axis*terminal_r*.15 if i<2 else -travel_direction*terminal_r*.15)).tolist()
            z['contact_follower_proxy_px']=c.tolist();z['contact_lag_px']=(c-np.asarray(z['root_position_proxy_px'])).tolist();z['footprint_radius_px']=float(rad)
            z['footprint_front_px']=float(.85*rad);z['footprint_tail_px']=float(1.85*rad);z['footprint_orientation_rad']=float(np.pi/4 if polarity==1 else -3*np.pi/4)
            z['gesture_phase']=phase;z['phase_candidate']=phase;z['relative_z_lowering_prior']=zrel
            z['relative_load_proxy']=float((rad/max(.05,press_r))**2) if deposit else 0.
            z['relative_terminal_load_prior']=load;z['relative_terminal_speed_prior']=.15 if i<2 else .25;z['relative_speed_playback_prior']=None;z['relative_playback_time_fraction']=None
            z['ink_deposition_candidate']=deposit;z['historical_contact_observed']=False;z['measured_z']=None;z['measured_force']=None;z['measured_time']=None;z['measured_speed']=None
            z['terminal_paper_motion_direction_rad']=float(np.pi/4 if i<2 else np.arctan2(-travel_direction[1],-travel_direction[0]));update_tip(z);ending.append(z)
    # Relative playback schedule: not measured time. It is separate from
    # observed arc fractions and from the arclength-fit footprint.
    t0=.12 if entry else 0.;t1=.88 if ending else 1.
    for j,z in enumerate(entry):z['gesture_time_fraction']=float(t0*j/max(1,len(entry)))
    for j,z in enumerate(pts):z['gesture_time_fraction']=float(t0+(t1-t0)*z.get('relative_playback_time_fraction',j/max(1,len(pts)-1)))
    for j,z in enumerate(ending):z['gesture_time_fraction']=float(t1+(1-t1)*(j+1)/max(1,len(ending)))
    timeline=entry+pts+ending
    previous=None;speeds=[]
    peak=max(.05,max(z['footprint_radius_px']for z in timeline))
    for z in timeline:
        z['relative_z_height_prior']=z.get('relative_z_lowering_prior',0.)
        z['relative_contact_load_proxy']=float((z['footprint_radius_px']/peak)**2) if z.get('ink_deposition_candidate',True)else 0.
        z['gesture_time_observed']=False
        speed=0. if previous is None else float(np.linalg.norm(np.asarray(z['root_position_proxy_px'])-np.asarray(previous['root_position_proxy_px']))/max(1e-6,z['gesture_time_fraction']-previous['gesture_time_fraction']))
        speeds.append(speed);previous=z
    vmax=max(1e-6,max(speeds))
    for z,v in zip(timeline,speeds):z['relative_root_speed_prior']=float(v/vmax)
    return pts,entry,ending

def fit_horizontal_gesture(mask,states,model,initial=True,terminal=True,initial_press_radius_hint=None):
    m=np.asarray(mask,bool)
    initial=bool(initial and eligible_horizontal(states));terminal=bool(terminal and horizontal_ending(states))
    if model not in ('teardrop','lag')or not(initial or terminal):return dict(status='not_horizontal_gesture_review',selected=False,entry_frames=[],terminal_frames=[],points=states,prediction=None)
    p=np.array([z['position_px']for z in states]);ij=np.rint(p).astype(int);support=np.zeros(m.shape,bool);support[ij[:,1],ij[:,0]]=True
    radius=max(2.,float(np.median([z['footprint_radius_px']for z in states])));target=m&(distance_transform_edt(~support)<=2.5*radius)
    yy,xx=np.ogrid[:m.shape[0],:m.shape[1]];rstart=max(4.,3*states[0]['footprint_radius_px']);rend=max(4.,3*states[-1]['footprint_radius_px'])
    start=(xx-p[0,0])**2+(yy-p[0,1])**2<=rstart*rstart;end=(xx-p[-1,0])**2+(yy-p[-1,1])**2<=rend*rend
    def score(pred):
        a=_metrics(target&start,pred&start);b=_metrics(target,pred);c=_metrics(target&end,pred&end);w=.50 if initial and terminal else .65
        q=w*b['iou']+(1-w)*(a['iou']+c['iou'])/2 if initial and terminal else w*b['iou']+(1-w)*(a['iou']if initial else c['iou'])
        return dict(score=q,start_fit=a,stroke_fit=b,end_fit=c)
    legacy=score(paint(states,m.shape,model))
    down=fit_horizontal_entry(m,states,model) if initial else None
    previous=score(down['prediction']) if down and down['selected']else legacy
    candidates=[];best=None
    for span in (.2,.45):
      for width in (.65,.85,1.0):
       for polarity in (1,-1):
        for lag in (.30,.60):
         for er in ((.55,.75)if terminal else(.65,)):
          pts,f,g=gesture_hypothesis(states,initial,terminal,span,width,polarity,lag,er,initial_press_radius_hint)
          pred=paint(pts,m.shape,model,f+g);fit=score(pred);record=dict(**fit,entry_span_r=span,entry_width_scale=width,axis_polarity=polarity,tip_lag_ratio=lag,terminal_size_ratio=er);candidates.append(record)
          if best is None or fit['score']>best['score']:best=dict(**record,points=pts,entry_frames=f,terminal_frames=g,prediction=pred)
    candidates.sort(key=lambda a:-a['score'])
    assert [z['position_px']for z in best['points']]==[z['position_px']for z in states]
    return dict(**best,prior_family_score_lower_than_legacy=bool(best['score']<legacy['score']),prior_family_score_lower_than_previous_downward=bool(best['score']<previous['score']),status='diagonal_horizontal_gesture_prior_fitted',selected=True,initial_diagonal=initial,terminal_diagonal_reverse_lift=terminal,legacy_aligned=legacy,previous_downward=previous,historical_entry_observed=False,historical_lift_observed=False,physical_z_observed=False,source_graph_modified=False,initial_region_radius_px=rstart,terminal_region_radius_px=rend,compared_candidates=candidates,warning='User-supplied motion prior; static silhouette does not establish root/tip force, timing or actual contact; virtual frames not observed points.')
