"""Independent initial brush contact hypothesis on fixed matched motion.

Paper-plane downward means +image y, not physical z. The vertical lowering,
contact-center displacement, footprint axis and observed pull direction are
four distinct quantities. All entry motion is unobserved simulation.
"""
from copy import deepcopy
import numpy as np
from scipy.ndimage import distance_transform_edt

def _unit(a):
    a=np.asarray(a,float);return a/max(1e-9,np.linalg.norm(a))

def _stamp(out,z,model,origin=(0,0)):
    x,y=np.asarray(z['footprint_center_px'])-origin;r=z['footprint_radius_px'];f=z['footprint_front_px'];b=z['footprint_tail_px'];phi=z['footprint_orientation_rad']
    if not z.get('ink_deposition_candidate',True) or r<=0:return
    box=max(r,f,b)+1;h,w=out.shape;x0=max(0,int(np.floor(x-box)));x1=min(w,int(np.ceil(x+box+1)));y0=max(0,int(np.floor(y-box)));y1=min(h,int(np.ceil(y+box+1)))
    if x0>=x1 or y0>=y1:return
    Y,X=np.ogrid[y0:y1,x0:x1];dx=X-x;dy=Y-y;A=dx*np.cos(phi)+dy*np.sin(phi);B=-dx*np.sin(phi)+dy*np.cos(phi)
    if model in ('edt','ellipse'):hit=(A/f)**2+(B/r)**2<=1
    else:
        width=np.where(A>=0,np.sqrt(np.maximum(0,1-(A/f)**2)),np.maximum(0,1+A/b))*r
        hit=(A>=-b)&(A<=f)&(np.abs(B)<=width)
    out[y0:y1,x0:x1]|=hit

def paint(states,shape,model,entry_frames=(),origin=(0,0)):
    pred=np.zeros(shape,bool)
    for f in entry_frames:_stamp(pred,f,model,origin)
    for s in states:_stamp(pred,s,model,origin)
    return pred

def eligible_horizontal(states):
    if len(states)<3:return False
    p=np.array([z['position_px']for z in states],float);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    j=min(len(p)-1,max(2,int(np.searchsorted(arc,4.0))))
    d=p[j]-p[0]
    return arc[j]>=2 and d[0]/max(1e-9,np.linalg.norm(d))>=.65

def entry_hypothesis(states,downward=True,entry_span_r=.45,relax_r=1.0,entry_width_scale=1.,axis_polarity=1,entry_angle_rad=None):
    """Make virtual hover/contact/press states plus independent transient
    rotation during rightward motion. Never alter position_px or points count.
    """
    if not states:return [],[]
    out=deepcopy(states);p=np.array([z['position_px']for z in states],float)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    r0=max(.5,float(states[0]['footprint_radius_px']))
    # Downward in paper coordinates; the physical z lowering is merely a prior.
    entry=np.array([np.cos(entry_angle_rad),np.sin(entry_angle_rad)]) if entry_angle_rad is not None else np.array([0.,1.]) if downward else np.array([np.cos(states[0]['tangent_orientation_rad']),np.sin(states[0]['tangent_orientation_rad'])])
    entry_axis=entry*axis_polarity;start_axis=float(np.arctan2(entry_axis[1],entry_axis[0]));motion_angle=float(np.arctan2(entry[1],entry[0]));d=entry_span_r*r0;press_radius=r0*entry_width_scale
    frames=[]
    for i,(name,zrel,load,t) in enumerate((('hover_lowering',1.0,0.,0.),('first_contact',0.,.18,.20),('press_in',0.,.65,.72),('pressed_transition',0.,1.,1.))):
        q=deepcopy(states[0]);radius=max(.04,press_radius*np.sqrt(load));q['position_px']=None;q['observed_position_px']=None
        q['footprint_center_px']=(p[0]-entry*d*(1-t)).tolist()
        q['footprint_radius_px']=radius;q['footprint_front_px']=radius*states[0]['footprint_front_px']/r0;q['footprint_tail_px']=radius*states[0]['footprint_tail_px']/r0
        q['footprint_orientation_rad']=start_axis;q['entry_paper_direction_rad']=motion_angle
        q['entry_phase']=name;q['entry_frame_index']=i;q['relative_z_lowering_prior']=zrel;q['relative_entry_load_prior']=load
        q['relative_load_proxy']=load;q['relative_entry_speed_prior']=0.10 if i else None
        q['relative_speed_playback_prior']=None;q['relative_playback_time_fraction']=None;q['phase_candidate']=name
        q['ink_deposition_candidate']=i>0;q['simulated_entry_only']=True;q['used_for_observed_graph']=False;q['historical_contact_observed']=False
        q['observed_boundary_halfwidth_px']=None;q['observed_boundary_asymmetry_px']=None
        q['rounded_head_px']=(np.asarray(q['footprint_center_px'])+entry_axis*q['footprint_front_px']).tolist();q['tapered_tip_candidate_px']=(np.asarray(q['footprint_center_px'])-entry_axis*q['footprint_tail_px']).tolist();frames.append(q)
    u=entry_axis.copy()
    for i,z in enumerate(out):
        original=np.array([np.cos(states[i]['footprint_orientation_rad']),np.sin(states[i]['footprint_orientation_rad'])])
        if i:
            alpha=-np.expm1(-(arc[i]-arc[i-1])/max(.25,r0*relax_r))
            u=_unit((1-alpha)*u+alpha*original)
        # Initial axis relaxes towards pulling orientation; later footprint exactly
        # reverts to the previous matched model rather than changing the whole stroke.
        if arc[i]>max(4.,4*r0*relax_r):u=original
        width_mult=1+(entry_width_scale-1)*np.exp(-arc[i]/max(.5,r0));radius=z['footprint_radius_px']*width_mult;z['footprint_radius_px']=float(radius);z['footprint_front_px']*=width_mult;z['footprint_tail_px']*=width_mult;ax=z['footprint_axial_shift_r'];lat=z['footprint_lateral_shift_r']
        center=p[i]+radius*(ax*u+lat*np.array([-u[1],u[0]]))
        # Independent contact-center approach. No new observed position.
        center-=entry*(d*.20*np.exp(-arc[i]/max(.5,r0)))
        z['entry_paper_direction_rad']=motion_angle;z['entry_phase']='right_pull_transition'if i==0 else 'elastic_reorientation'if arc[i]<=max(4.,4*r0*relax_r)else'pull'
        z['footprint_orientation_rad']=float(np.arctan2(u[1],u[0]));z['footprint_center_px']=center.tolist();z['rounded_head_px']=(center+u*z['footprint_front_px']).tolist();z['tapered_tip_candidate_px']=(center-u*z['footprint_tail_px']).tolist();z['relative_z_lowering_prior']=0.
        z['simulated_entry_only']=False
    peak=max(z['footprint_radius_px']for z in out)
    for z in out:z['relative_load_proxy']=float((z['footprint_radius_px']/peak)**2)
    return out,frames

def _metrics(a,b):
    hit=int((a&b).sum());extra=int((~a&b).sum());miss=int((a&~b).sum())
    return dict(iou=hit/max(1,hit+extra+miss),overlap=hit,excess=extra,missing=miss)

def fit_horizontal_entry(mask,states,model):
    """Fixed finite candidate fit on the observed silhouette, no historical
    inference. The downward-entry family is the supplied writing prior;
    aligned baseline is retained as diagnostic, not selected for playback.
    """
    m=np.asarray(mask,bool)
    if model not in ('teardrop','lag') or not eligible_horizontal(states):
        return dict(status='not_horizontal_entry_review',selected=False,entry_frames=[],points=states,prediction=None)
    p=np.array([z['position_px']for z in states],float);ij=np.rint(p).astype(int);support=np.zeros(m.shape,bool);support[ij[:,1],ij[:,0]]=True
    radius=max(2.,float(np.median([z['footprint_radius_px']for z in states])));band=distance_transform_edt(~support)<=2.5*radius;target=m&band
    yy,xx=np.ogrid[:m.shape[0],:m.shape[1]];start_r=max(4.,3*states[0]['footprint_radius_px']);start=(xx-p[0,0])**2+(yy-p[0,1])**2<=start_r**2
    base=paint(states,m.shape,model)
    # Metrics within a common local region for all compared models.
    def score(pred):
        a=_metrics(target&start,pred&start);b=_metrics(target,pred);return .65*a['iou']+.35*b['iou'],a,b
    old=score(base);candidates=[];best=None
    for span in (.20,.45,.70):
        for relax in (.65,1.25):
            for width in (.65,.85,1.0):
                for polarity in (1,-1):
                    pts,frames=entry_hypothesis(states,True,span,relax,width,polarity);pred=paint(pts,m.shape,model,frames)
                    s,local,whole=score(pred);record=dict(score=s,start_fit=local,stroke_fit=whole,entry_span_r=span,relax_r=relax,entry_width_scale=width,axis_polarity=polarity);candidates.append(record)
                    if best is None or s>best['score']:best=dict(**record,points=pts,entry_frames=frames,prediction=pred)
    candidates.sort(key=lambda z:-z['score'])
    assert [z['position_px']for z in best['points']]==[z['position_px']for z in states]
    return dict(**best,status='downward_entry_prior_fitted',selected=True,entry_prior='paper_plane_top_to_bottom_then_right',physical_z_observed=False,historical_entry_observed=False,start_region_radius_px=start_r,aligned_baseline=dict(score=old[0],start_fit=old[1],stroke_fit=old[2]),aligned_baseline_better=bool(old[0]>best['score']),target_region='same matched-path local band; may contain crossing ink',compared_candidates=candidates,tip_axis_history_observed=False,source_graph_modified=False)

def dictionary_entry_types(archive,character):
    """Read explicit KanjiVG stroke types without changing legacy reconstruction.
    Type information is a prior and only identifies horizontal-opening guides.
    """
    import zipfile,xml.etree.ElementTree as E,re
    if not archive or not isinstance(character,str) or len(character)!=1:return {}
    name=f'{ord(character):05x}.svg'
    try:
        with zipfile.ZipFile(archive)as z:
            names=[n for n in z.namelist()if n==name or n.endswith('/'+name)]
            if len(names)!=1:return {}
            root=E.fromstring(z.read(names[0]))
    except (OSError,ValueError,zipfile.BadZipFile,E.ParseError):return {}
    result={}
    for q in root.iter('{http://www.w3.org/2000/svg}path'):
        match=re.search(r'-s(\d+)$',q.attrib.get('id',''));kind=q.attrib.get('{http://kanjivg.tagaini.net}type')
        if match and kind:result[int(match.group(1))]=kind
    return result

def horizontal_opening_type(kind):
    # Explicit common horizontal and horizontal-turn opening strokes. A
    # slash-marked ambiguous stroke type is not coerced to horizontal.
    return isinstance(kind,str) and '/'not in kind and kind[0] in '㇐㇕㇆㇇㇖㇊㇍㇎㇠㇈'
