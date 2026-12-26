"""Static-image, graph-preserving pen/brush contact hypothesis fitting.

Shape parameters and playback values are not measured brush dynamics.
"""
from collections import Counter
import math
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from .jpstroke import thin, graph
from .continuous_geometry import geom_paths
from .glyph_budget import mask_evidence
from .residual_trace import vanished_ink_components

MODES=('edt','ellipse','teardrop','lag')

def _unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)

def _state(points,radii,model,phase='observed',lag_px=2.,offset=0.,scale=1.,initial_fragment=True,terminal_fragment=True):
    p=np.asarray(points,float); r=np.asarray(radii,float)*scale
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    s=arc/max(1.,arc[-1])
    if len(p)>1:
        t=_unit(gaussian_filter1d(np.gradient(p,axis=0),1.5,axis=0,mode='nearest'))
        turn=np.clip(np.abs(np.gradient(np.unwrap(np.arctan2(t[:,1],t[:,0]))))*3,0,1)
    else: t=np.array([[1.,0.]]);turn=np.zeros(1)
    # The observed radius remains the primary evidence. Shape phases are candidate priors.
    press=np.exp(-((s-.06)/.10)**2) if initial_fragment else np.zeros_like(s)
    release=np.clip((s-.72)/.28,0,1) if terminal_fragment else np.zeros_like(s)
    if phase=='press_pull':r=r*(.88+.14*press+.15*turn)
    elif phase=='stop_press':r=r*(.88+.14*press+.15*turn+.35*np.exp(-((s-.98)/.10)**2)*terminal_fragment)
    elif phase=='taper':r=r*(.90+.18*press+.15*turn)*(1-.72*release)
    r=np.clip(r,.45,24.)
    desired=np.stack([np.cos(np.arctan2(t[:,1],t[:,0])+offset),np.sin(np.arctan2(t[:,1],t[:,0])+offset)],1)
    u=desired.copy()
    if model=='lag':
        for i in range(1,len(p)):
            alpha=-np.expm1(-(arc[i]-arc[i-1])/max(lag_px,1e-6))
            u[i]=_unit((1-alpha)*u[i-1]+alpha*desired[i])
    speed=np.clip((.22+.68*np.sqrt(np.sin(np.pi*s)))*(1-.65*turn)+.25*release,.1,1.)
    if phase=='stop_press' and terminal_fragment:speed=np.clip(speed*(1-.60*np.exp(-((s-.98)/.12)**2)),.08,1.)
    if model=='edt':front=tail=r
    elif model=='ellipse':front=tail=1.45*r
    else:front=.85*r;tail=1.85*r
    return p,arc,s,r,t,u,front,tail,turn,speed

def render(points,radii,shape,model='lag',phase='observed',lag_px=2.,offset=0.,scale=1.,playback_speed=None,axial_shift=0.,lateral_shift=0.,initial_fragment=True,terminal_fragment=True):
    """Sweep compact asymmetric contact. Timing is absent from shape equations."""
    if model not in MODES or phase not in ('observed','press_pull','taper','stop_press'):raise ValueError('unknown footprint/phase')
    p,arc,s,r,t,u,front,tail,turn,speed=_state(points,radii,model,phase,lag_px,offset,scale,initial_fragment,terminal_fragment)
    if playback_speed is not None:
        v=np.asarray(playback_speed,float)
        if v.shape!=speed.shape or np.any(v<=0):raise ValueError('playback speeds must be positive per point')
        speed=v
    center=p+r[:,None]*(axial_shift*u+lateral_shift*np.stack([-u[:,1],u[:,0]],1))
    pred=np.zeros(shape,bool);h,w=shape
    for (x,y),radius,(ux,uy),f,b in zip(center,r,u,front,tail):
        box=max(radius,f,b)+1; x0=max(0,int(np.floor(x-box)));x1=min(w,int(np.ceil(x+box+1)));y0=max(0,int(np.floor(y-box)));y1=min(h,int(np.ceil(y+box+1)))
        yy,xx=np.ogrid[y0:y1,x0:x1];dx=xx-x;dy=yy-y
        a=dx*ux+dy*uy; z=-dx*uy+dy*ux
        if model in ('edt','ellipse'):hit=(a/f)**2+(z/radius)**2<=1
        else:
            width=np.where(a>=0,np.sqrt(np.maximum(0,1-(a/f)**2)),np.maximum(0,1+a/b))*radius
            hit=(a>=-b)&(a<=f)&(np.abs(z)<=width)
        pred[y0:y1,x0:x1]|=hit
    relative_t=np.r_[0.,np.cumsum(np.diff(arc)/np.maximum(.1,(speed[1:]+speed[:-1])*.5))]
    relative_t=relative_t/max(1e-9,relative_t[-1])
    info=[]
    for i,xy in enumerate(p):
        ph='observed_width' if phase=='observed' else 'stop_repress' if phase=='stop_press' and terminal_fragment and s[i]>.86 else 'initial_press' if initial_fragment and s[i]<.12 else 'flick_candidate' if s[i]>.72 and np.max(turn[max(0,i-5):i+1])>.35 and phase=='taper' and terminal_fragment else 'sweep_release' if s[i]>.72 and phase=='taper' and terminal_fragment else 'turn_press' if turn[i]>.35 else 'pull'
        info.append(dict(position_px=xy.tolist(),footprint_center_px=center[i].tolist(),footprint_axis_offset_rad=float(offset),footprint_lateral_shift_r=float(lateral_shift),footprint_axial_shift_r=float(axial_shift),arc_fraction=float(s[i]),footprint_radius_px=float(r[i]),footprint_front_px=float(front[i]),footprint_tail_px=float(tail[i]),footprint_orientation_rad=float(np.arctan2(u[i,1],u[i,0])),tangent_orientation_rad=float(np.arctan2(t[i,1],t[i,0])),relative_load_proxy=float((r[i]/max(1.,np.max(r)))**2),relative_speed_playback_prior=float(speed[i]),relative_playback_time_fraction=float(relative_t[i]),phase_candidate=ph,measured_force=None,measured_speed=None,measured_time=None,measured_shaft_tilt=None,measured_shaft_azimuth=None))
    return pred,info

def metrics(mask,pred):
    tp=int(np.count_nonzero(mask&pred));fp=int(np.count_nonzero(~mask&pred));fn=int(np.count_nonzero(mask&~pred))
    return dict(iou=tp/max(1,tp+fp+fn),overlap=tp,excess=fp,missing=fn,source_pixels=int(mask.sum()),prediction_pixels=int(pred.sum()))

def _edge(a,b):return tuple(sorted((int(a),int(b))))

def _paths_from_pairs(n,edges,pairs):
    todo=set(edges);paths=[]
    def go(a,b):
        q=[a,b];todo.remove(_edge(a,b))
        while (b,a) in pairs:
            c=pairs[b,a]
            if _edge(b,c) not in todo:break
            todo.remove(_edge(b,c));q.append(c);a,b=b,c
        return q
    for a,b in sorted(edges):
        if _edge(a,b) not in todo:continue
        if (a,b) not in pairs:paths.append(go(a,b))
        elif (b,a) not in pairs:paths.append(go(b,a))
    while todo:
        a,b=min(todo);paths.append(go(a,b))
    seen={a for q in paths for a in q}
    paths += [[i]for i in range(n)if i not in seen]
    assert Counter(_edge(a,b) for q in paths for a,b in zip(q,q[1:]))==Counter(edges)
    return paths

def candidate_paths(p,rows,cols,degree,max_candidates=5):
    """Generate complete edge-disjoint partitions from observed junction choices."""
    base,pairs,_=geom_paths(p,rows,cols,degree)
    edges={_edge(a,b)for a,b in zip(rows,cols)}
    adj={i:[]for i in range(len(p))}
    for a,b in sorted(edges):adj[a].append(b);adj[b].append(a)
    trans={}
    for q in base:
        for a,b,c in zip(q,q[1:],q[2:]):trans[b,a]=c;trans[b,c]=a
    result=[('geometry',base)]
    if max_candidates==1:return result
    for v in sorted(adj,key=lambda x:(-len(adj[x]),x)):
        ns=adj[v]
        if len(ns)<3:continue
        options=[(a,b)for i,a in enumerate(ns)for b in ns[i+1:] if trans.get((v,a))!=b]
        for a,b in options:
            alt={k:u for k,u in trans.items()if k[0]!=v or (k[1] not in (a,b)and u not in (a,b))}
            alt[v,a]=b;alt[v,b]=a
            rest=[u for u in ns if u not in (a,b) and (v,u)not in alt]
            if len(rest)==2:alt[v,rest[0]]=rest[1];alt[v,rest[1]]=rest[0]
            result.append((f'junction_{v}_{a}_{b}',_paths_from_pairs(len(p),edges,alt)))
            if len(result)>=max_candidates:return result
    return result

def _fit_path(points,radii,mask,model,allow_reverse=True,terminal_fragment=True,initial_fragment=True):
    # Direction and phase chosen before final route ranking by local silhouette.
    p=np.asarray(points); rr=np.asarray(radii)
    # Use a local rectangle for rasterization and a distance-based ownership region.
    margin=int(np.ceil(np.max(rr)*3+4));lo=np.maximum(np.floor(p.min(0)-margin).astype(int),0);hi=np.minimum(np.ceil(p.max(0)+margin+1).astype(int),np.asarray(mask.shape[::-1]))
    region=mask[lo[1]:hi[1],lo[0]:hi[0]]; local=p-lo
    support=np.zeros(region.shape,bool); ij=np.rint(local).astype(int);support[ij[:,1],ij[:,0]]=True
    local_band=distance_transform_edt(~support)<=max(2.,float(np.median(rr))*2.4)
    target=region&local_band
    proposals=[]
    for reverse in (False,True) if allow_reverse and len(p)>1 else (False,):
        ps=local[::-1]if reverse else local;rs=rr[::-1]if reverse else rr
        for phase in ('observed',) if model in ('edt','ellipse')else ('observed','press_pull','taper','stop_press')if terminal_fragment else ('observed','press_pull'):
            for scale in (.85,1.0):
                pred,states=render(ps,rs,region.shape,model,phase,scale=scale,lag_px=max(1.,float(np.median(rr))*.85),initial_fragment=initial_fragment,terminal_fragment=terminal_fragment)
                fit=metrics(target,pred)
                # local foreground from another crossing arm remains evidence, not assigned ownership.
                proposals.append((fit['iou'],reverse,phase,scale,pred,states,fit))
    # A small, fixed angle/contact-center search around the best phase in each
    # direction. No physical shaft angle is inferred. Keep observed path intact.
    if model in ('lag','teardrop'):
        for reverse in (False,True) if allow_reverse and len(p)>1 else (False,):
            seed=max((x for x in proposals if x[1]==reverse),key=lambda x:x[0])
            ps=local[::-1]if reverse else local;rs=rr[::-1]if reverse else rr
            for angle,ax,lat in ((-.30,.22,0.),(.30,.22,0.),(0.,.35,0.),(0.,.15,-.25),(0.,.15,.25)):
                pred,states=render(ps,rs,region.shape,model,seed[2],scale=seed[3],lag_px=max(1.,float(np.median(rr))*.85),offset=angle,axial_shift=ax,lateral_shift=lat,initial_fragment=initial_fragment,terminal_fragment=terminal_fragment)
                fit=metrics(target,pred);proposals.append((fit['iou'],reverse,seed[2],seed[3],pred,states,fit))
    proposals.sort(key=lambda x:-x[0]);best=proposals[0]
    opposite=max((x[0]for x in proposals if x[1]!=best[1]),default=None)
    ambiguous=opposite is None or best[0]-opposite<.025
    for st in best[5]:
        st['position_px']=(np.asarray(st['position_px'])+lo).tolist();st['footprint_center_px']=(np.asarray(st['footprint_center_px'])+lo).tolist()
        st['confidence']='unconfirmed_shape_fit';st['direction_confirmed']=False
    return lo,hi,best,opposite,ambiguous,len(proposals)

def fit_path_sets(mask,points,radii,candidates,model='lag'):
    """Rank alternative graph partitions by actual silhouette residual, not a post-hoc overlay."""
    cache={}; summaries=[];best=None
    for key,paths in candidates:
        pred=np.zeros(mask.shape,bool);strokes=[]; count=0;local_iou=[]
        for q in paths:
            cache_key=tuple(q)
            if cache_key not in cache:cache[cache_key]=_fit_path(points[q],radii[q],mask,model)
            lo,hi,fit,opp,amb,num=cache[cache_key]
            pred[lo[1]:hi[1],lo[0]:hi[0]]|=fit[4];count+=num;local_iou.append(fit[0])
            strokes.append(dict(vertex_ids=list(map(int,q[::-1]if fit[1]else q)),direction_candidate='reversed'if fit[1]else 'forward',direction_confirmed=False,direction_ambiguous=amb,opposite_iou=opp,direction_score_margin=None if opp is None else float(fit[0]-opp),phase_candidate=fit[2],scale=fit[3],shape_score=fit[0],confidence='relative_shape_score_uncalibrated',fit_metrics=fit[6],points=fit[5]))
        m=metrics(mask,pred)
        # Union fit is primary. Mean local shape fit breaks near ties, no label/order prior.
        score=.9*m['iou']+.1*(float(np.mean(local_iou))if local_iou else 0.)
        summary=dict(candidate=key,score=score,fit_metrics=m,paths=len(paths),local_trials=count,vertex_paths=[list(map(int,q))for q in paths])
        summaries.append(summary)
        if best is None or score>best[0]:best=(score,key,strokes,pred)
    summaries.sort(key=lambda x:-x['score'])
    return dict(model=model,candidates=summaries,selected_candidate=best[1],strokes=best[2],fit_metrics=summaries[0]['fit_metrics'],route_ambiguous=len(summaries)>1 and summaries[0]['score']-summaries[1]['score']<.015,unique_path_fits=len(cache)),best[3]

def contact_review(mask,origin=(0,0),mode='brush',max_pixels=100000,max_vertices=1800,max_candidates=5):
    """Separate pen / brush / auto review; never replaces recognition or dictionary order."""
    if mode not in ('pen','brush','auto'):raise ValueError('explicit contact mode required')
    if max_candidates<1 or max_candidates>12:raise ValueError('max_candidates must be 1..12')
    if max_vertices<1 or max_vertices>6000 or max_pixels<1 or max_pixels>1000000:raise ValueError('invalid static review budget')
    m=np.asarray(mask,bool)
    if m.ndim!=2:raise ValueError('expected 2D mask')
    source=mask_evidence(m);common=dict(source=source,origin_px=list(map(int,origin)),mode=mode,model_version='contact_sweep_arclength_v1',historical_order_observed=False,used_for_recognition=False,used_for_ordered_reconstruction=False,observed_geometry_replaced=False)
    if m.size>max_pixels:return dict(common,status='review_budget',source_unassigned=source)
    sk=thin(np.pad(m,1));p,rows,cols,_,degree=graph(sk);p=p-1
    if not len(p) or len(p)>max_vertices:return dict(common,status='empty_or_budget',source_unassigned=source)
    edt=distance_transform_edt(np.pad(m,1));r=edt[p[:,1].astype(int)+1,p[:,0].astype(int)+1]
    candidates=candidate_paths(p,rows,cols,degree,max_candidates)
    models=('edt',)if mode=='pen'else ('ellipse','teardrop','lag')if mode=='brush'else MODES
    all_fits=[]
    for model in models:
        result,pred=fit_path_sets(m,p,r,candidates,model)
        result['predicted_footprint']=mask_evidence(pred)
        # preserve unexplained source pixels and overspill; prediction is not observation.
        result['unexplained_source']=mask_evidence(m&~pred)
        result['predicted_excess']=mask_evidence(pred&~m)
        all_fits.append(result)
        for stroke in result['strokes']:
            for z in stroke['points']:
                xy=np.asarray(z['position_px']);phi=z['footprint_orientation_rad'];normal=np.array([-np.sin(phi),np.cos(phi)]);width=[]
                for sign in (-1,1):
                    distance=0.
                    for k in range(1,65):
                        sample=np.rint(xy+sign*normal*k*.5).astype(int);xx,yy=sample
                        if not (0<=xx<m.shape[1] and 0<=yy<m.shape[0] and m[yy,xx]):break
                        distance=k*.5
                    width.append(distance)
                z['observed_boundary_halfwidth_px']=width
                z['observed_boundary_asymmetry_px']=width[1]-width[0]
                z['position_px']=(np.asarray(z['position_px'])+origin).tolist();z['footprint_center_px']=(np.asarray(z['footprint_center_px'])+origin).tolist()
    edge_set={_edge(a,b)for a,b in zip(rows,cols)}
    for fit in all_fits:
        ee=Counter(_edge(a,b)for s in fit['strokes'] for a,b in zip(s['vertex_ids'],s['vertex_ids'][1:]))
        vv={a for s in fit['strokes'] for a in s['vertex_ids']}
        assert set(ee)==edge_set and max(ee.values(),default=1)==1 and vv==set(range(len(p)))
    return dict(common,status='static_contact_hypotheses',models=all_fits,classification_confirmed=False,graph_vertices=len(p),graph_edges=len(edge_set),all_edges_preserved=True,observed_vertices_px=(p+origin).astype(int).tolist(),observed_edges=[list(x)for x in sorted(edge_set)],vanished_ink=vanished_ink_components(np.pad(m,1),sk,(origin[0]-1,origin[1]-1)),warning='Footprint, load, phase and direction are static hypotheses; speed is playback prior, no measured force/time/shaft angle or historical order. Predicted ink is not observed ink.')

def gap_contact_hypotheses(mask,fragments,origin=(0,0),grayscale=None):
    """Static same-dictionary-guide gap review. A candidate latent curve is
    never an observed graph edge and never contributes to rendered ink/IoU.
    """
    m=np.asarray(mask,bool);origin=np.asarray(origin,float);out=[]
    gray=None if grayscale is None else np.asarray(grayscale,float)
    if gray is not None and gray.shape!=m.shape:raise ValueError('grayscale/mask shape mismatch')
    if gray is not None and np.any(m) and np.any(~m) and np.median(gray[m])>np.median(gray[~m]):gray=255-gray
    for j,(a,b) in enumerate(zip(fragments,fragments[1:])):
        if not a or not b:continue
        x=np.array([[z['x_px'],z['y_px']]for z in a],float);y=np.array([[z['x_px'],z['y_px']]for z in b],float)
        A=x[-1];B=y[0];d=B-A;L=float(np.linalg.norm(d));axis=_unit(d)
        u=_unit(A-x[max(0,len(x)-5)]) if len(x)>1 else None
        v=_unit(y[min(4,len(y)-1)]-B) if len(y)>1 else None
        alignment=None if u is None or v is None or L<1e-9 else float(min(u@axis,v@axis,u@v))
        endpoint_alignments=[float(q@axis) for q in (u,v) if q is not None] if L>=1e-9 else []
        # Arc-only geometric evidence: limit candidate to near-collinear,
        # locally bounded discontinuities. No pressure/time relationship is assumed.
        extent=min(float(np.sum(np.linalg.norm(np.diff(x,axis=0),axis=1))),float(np.sum(np.linalg.norm(np.diff(y,axis=0),axis=1))))
        plausible=alignment is not None and alignment>.5 and 1.0<L<=max(4.,min(24.,.75*extent))
        latent=[];blank=None;weak=None
        # Broader review-only hypothesis survives when one local tangent is
        # too short to estimate or the gap is longer than nearby fragments.
        # These are not graph edges or accepted contact.
        review_candidate=bool(endpoint_alignments and min(endpoint_alignments)>.5 and L<=24 and L>1 and (alignment is None or alignment>.5))
        if review_candidate:
            t=np.linspace(0,1,min(65,max(3,int(np.ceil(L*2))+1)))[:,None];D=L*.5;U=u if u is not None else axis;V=v if v is not None else axis
            curve=(2*t**3-3*t**2+1)*A+(t**3-2*t**2+t)*D*U+(-2*t**3+3*t**2)*B+(t**3-t**2)*D*V
            local=np.rint(curve-origin).astype(int);xx=local[:,0];yy=local[:,1];valid=(xx>=0)&(xx<m.shape[1])&(yy>=0)&(yy<m.shape[0])
            if np.all(valid):
                latent=curve.tolist();blank=float(np.mean(~m[yy,xx]))
                if gray is not None:
                    ij=np.unique(local[~m[yy,xx]],axis=0);darkness=[];differ=[]
                    for xx,yy in ij:
                        patch=gray[max(0,yy-3):yy+4,max(0,xx-3):xx+4];mk=m[max(0,yy-3):yy+4,max(0,xx-3):xx+4]
                        paper=patch[~mk]
                        if len(paper):darkness.append(float(gray[yy,xx]));differ.append(float(np.median(paper)-gray[yy,xx]))
                    if differ:weak=dict(sample_count=len(differ),median_darkening_vs_local_paper=float(np.median(differ)),max_darkening_vs_local_paper=float(np.max(differ)),median_intensity=float(np.median(darkness)),interpretation='unconfirmed grayscale contrast only')
        out.append(dict(after_fragment=j,before_fragment=j+1,distance_px=L,tangent_alignment=alignment,endpoint_tangent_alignments=endpoint_alignments,shorter_fragment_extent_px=extent,static_continuity_geometrically_plausible=bool(latent)and plausible,latent_review_grade='local_supported'if latent and plausible else 'weak_geometry_only'if latent else 'no_local_support',latent_continuation_points_px=latent,latent_only=True,used_for_observed_graph=False,used_for_ink_render_or_score=False,latent_path_blank_fraction=blank,weak_ink_evidence=weak,continuous_contact_with_missing_deposition='candidate'if latent else 'not_supported_by_local_geometry',fast_motion_or_dry_ink_or_split_bristles='unmeasured_possible_causes',true_lift='alternative_unconfirmed',historical_contact_through_gap=None,relative_gap_speed=None,warning='Static scan cannot determine contact or speed through this gap. Dashed candidate is not observed ink.'))
    return out

def ordered_contact_review(mask,reconstruction,origin=(0,0),mode='brush',max_pixels=100000,max_points=12000,grayscale=None,dictionary_archive=None):
    """Fit contact states only along the existing dictionary-matched motion.

    A fragment is traversed in its original dictionary-guided order/direction,
    with a simulator restart at each observed gap, not a confirmed real lift. No freely ranked geometry or reverse
    candidate can change the sequence. Residual paths remain review-only.
    """
    if mode not in ('pen','brush','auto'):raise ValueError('explicit contact mode required')
    m=np.asarray(mask,bool);origin=np.asarray(origin,int)
    if m.ndim!=2 or origin.shape!=(2,):raise ValueError('invalid mask/origin')
    source=mask_evidence(m)
    common=dict(source=source,origin_px=origin.tolist(),mode=mode,model_version='ordered_contact_sweep_arclength_gesture_v3',historical_order_observed=False,used_for_recognition=False,used_for_ordered_reconstruction=False,observed_geometry_replaced=False,character=reconstruction.get('character'),motion_source='existing_dictionary_matched_trajectory',dictionary_direction_preserved=True,classification_confirmed=False)
    from .brush_entry import dictionary_entry_types,horizontal_opening_type
    guide_types=dictionary_entry_types(dictionary_archive,reconstruction.get('character')) if dictionary_archive else {}
    common['entry_guide_type_source']='KanjiVG explicit stroke type' if guide_types else 'observed-start geometry only; reference type unavailable'
    st=reconstruction.get('strokes',[])
    n=sum(len(f)for s in st for f in s.get('fragments',[]))
    if m.size>max_pixels or n>max_points:return dict(common,status='review_budget',source_unassigned=source)
    if not st or not n:return dict(common,status='no_matched_dictionary_motion',source_unassigned=source)
    edt=distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
    g,gr,gc,_,_=graph(thin(np.pad(m,1)));g=g-1
    vertex_set={tuple(map(int,z))for z in g}
    edge_set={tuple(sorted((tuple(map(int,g[a])),tuple(map(int,g[b])))))for a,b in zip(gr,gc)}
    # A dictionary reconstruction can intentionally repeat an observed edge.
    # Report that independently; it is not a new path.
    seen=Counter()
    for stroke in st:
        for f in stroke.get('fragments',[]):
            pts=[(float(z['x_px'])-int(origin[0]),float(z['y_px'])-int(origin[1]))for z in f]
            seen.update(tuple(sorted((a,b)))for a,b in zip(pts,pts[1:]))
    common['graph_vertices']=len(vertex_set);common['graph_edges']=len(edge_set)
    common['source_repeated_unique_edges']=sum(v>1 for v in seen.values())
    common['source_extra_edge_traversals']=sum(max(0,v-1)for v in seen.values())
    models=('edt',)if mode=='pen'else ('ellipse','teardrop','lag')if mode=='brush'else MODES
    all_fits=[]
    for model in models:
        pred=np.zeros(m.shape,bool);strokes=[]
        for s in st:
            fragments=[];initial_press_radius_hint=None
            for j,f in enumerate(s.get('fragments',[])):
                if not f:continue
                # Matching already produced source coordinates. Do not resample.
                p=np.array([[z['x_px'],z['y_px']]for z in f],float)-origin
                ij=np.rint(p).astype(int)
                if np.any(p!=ij) or np.any(ij<0) or np.any(ij[:,0]>=m.shape[1])or np.any(ij[:,1]>=m.shape[0]) or not np.all(m[ij[:,1],ij[:,0]]):
                    # A malformed input must not generate a fictitious sweep.
                    fragments.append(dict(fragment_index=j,status='invalid_observed_coordinates',source_points=f,simulated=False));continue
                if any(tuple(z)not in vertex_set for z in ij) or any(tuple(sorted((tuple(a),tuple(b))))not in edge_set for a,b in zip(ij,ij[1:])):
                    fragments.append(dict(fragment_index=j,status='not_observed_graph_edge',source_points=f,simulated=False));continue
                r=edt[ij[:,1],ij[:,0]]
                lo,hi,best,_,_,trials=_fit_path(p,r,m,model,allow_reverse=False,terminal_fragment=j==len(s.get('fragments',[]))-1,initial_fragment=j==0)
                assert best[1] is False
                # Explicit diagonal entry and terminal gesture are virtual
                # contact phases; preserve the exact dictionary-matched path.
                entry_review=dict(status='not_horizontal_brush_gesture',selected=False)
                entry_frames=[];terminal_frames=[];points=best[5];fit_metrics=best[6]
                kind=guide_types.get(s.get('stroke_index'))
                guide_ok=horizontal_opening_type(kind) if dictionary_archive else True
                pure_horizontal=bool(isinstance(kind,str) and kind.startswith('㇐') and '/'not in kind)if dictionary_archive else True
                initial_ok=j==0 and guide_ok
                terminal_ok=j==len(s.get('fragments',[]))-1 and pure_horizontal
                if model in ('teardrop','lag') and (initial_ok or terminal_ok):
                    from .brush_gesture import fit_horizontal_gesture
                    candidate=fit_horizontal_gesture(m,points,model,initial=initial_ok,terminal=terminal_ok,initial_press_radius_hint=initial_press_radius_hint)
                    if candidate['selected']:
                        pred|=candidate['prediction'];points=candidate['points'];entry_frames=candidate['entry_frames'];terminal_frames=candidate['terminal_frames'];fit_metrics=candidate['stroke_fit']
                        entry_review={k:v for k,v in candidate.items()if k not in ('points','entry_frames','terminal_frames','prediction')}
                        if entry_frames:initial_press_radius_hint=entry_frames[-1]['footprint_radius_px']
                    else:pred[lo[1]:hi[1],lo[0]:hi[0]]|=best[4]
                else:pred[lo[1]:hi[1],lo[0]:hi[0]]|=best[4]
                entry_review['dictionary_stroke_type']=kind
                entry_review['entry_eligibility_basis']='explicit dictionary type and matched-start/end geometry'if dictionary_archive else 'matched geometry only, not verified guide type'
                gesture_coords=('footprint_center_px','rounded_head_px','tapered_tip_candidate_px','bristle_tip_candidate_px','bristle_tip_motion_proxy_px','root_position_proxy_px','contact_follower_proxy_px')
                for ef in entry_frames+terminal_frames:
                    for coord in gesture_coords:
                        if coord in ef:ef[coord]=(np.asarray(ef[coord])+origin).tolist()
                for z in points:
                    xy=np.asarray(z['position_px']);phi=z['footprint_orientation_rad'];normal=np.array([-np.sin(phi),np.cos(phi)]);width=[]
                    for sign in (-1,1):
                        distance=0.
                        for k in range(1,65):
                            q=np.rint(xy+sign*normal*k*.5).astype(int);xx,yy=q
                            if not(0<=xx<m.shape[1]and 0<=yy<m.shape[0]and m[yy,xx]):break
                            distance=k*.5
                        width.append(distance)
                    z['observed_boundary_halfwidth_px']=width;z['observed_boundary_asymmetry_px']=width[1]-width[0]
                    z['position_px']=(xy+origin).tolist();z['footprint_center_px']=(np.asarray(z['footprint_center_px'])+origin).tolist()
                    for coord in gesture_coords[1:]:
                        if coord in z:z[coord]=(np.asarray(z[coord])+origin).tolist()
                    z['motion_direction_source']='dictionary_matched_direction';z['historical_direction_observed']=False
                assert [z['position_px']for z in points]==[[float(z['x_px']),float(z['y_px'])]for z in f]
                fragments.append(dict(fragment_index=j,simulated=True,render_contact_reset_before=True,render_contact_reset_after=True,historical_lift_observed=None,contact_before='dictionary_stroke_start_prior'if j==0 else 'same_stroke_gap_contact_unknown',contact_after='dictionary_stroke_end_prior'if j==len(s.get('fragments',[]))-1 else 'same_stroke_gap_contact_unknown',phase_candidate=best[2],scale=best[3],fit_metrics=fit_metrics,trials=trials,points=points,entry_review=entry_review,simulated_entry_frames=entry_frames,simulated_terminal_frames=terminal_frames,direction_reversed=False))
            strokes.append(dict(stroke_index=s.get('stroke_index'),stroke_id=s.get('stroke_id'),status=s.get('status'),gap_count=s.get('gap_count'),source_reused_edge_fraction=s.get('reused_edge_fraction'),gap_contact_hypotheses=gap_contact_hypotheses(m,s.get('fragments',[]),origin,grayscale),fragments=fragments,matched_fragment_count=sum(x.get('simulated',False)for x in fragments)))
        result=dict(model=model,strokes=strokes,fit_metrics=metrics(m,pred),predicted_footprint=mask_evidence(pred),unexplained_source=mask_evidence(m&~pred),predicted_excess=mask_evidence(pred&~m))
        result['simulated_points']=sum(len(f['points'])for s in strokes for f in s['fragments']if f.get('simulated'))
        result['simulated_fragments']=sum(s['matched_fragment_count']for s in strokes)
        assert result['simulated_points']<=n
        all_fits.append(result)
    return dict(common,status='ordered_contact_hypotheses',models=all_fits,source_dictionary_strokes=len(st),source_matched_points=n,source_ordered_geometry=reconstruction.get('geometry_evidence'),source_unassigned_paths=reconstruction.get('unassigned_paths',[]),source_unassigned_ink_components=reconstruction.get('unassigned_ink_components',[]),warning='Motion uses the existing dictionary-matched order and direction, not inferred historical writing order. Missing/unassigned lines are not simulated. Contact rendering restarts at observed fragments without asserting a historical lift; missing deposition and a true lift are both possible. Footprint fit is only a static proxy; force, time and shaft tilt are unmeasured.')
