"""Opt-in review of ordered routes on observed skeleton edges, not character recognition.

Multiple dictionary-forward anchor paths and crossing alternatives are ranked;
no selected route mutates established reconstruction or erases unused ink.
"""
import numpy as np
from scipy import ndimage as ndi,sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from .jpstroke import thin,graph,coord_norm,resample,seg_dist
from .reconstruction import reconstruct_from_label,ordered_templates,align_guides

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def path_key(parts):
    return tuple(tuple(map(int,z))for z in parts)
def arc_sample(p,n=48):
    if len(p)<2:return np.repeat(p[:1],n,axis=0)
    a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,a[-1],n),a,p[:,j])for j in range(2)],axis=1)

def directional_route(guide,p,rows,cols,lengths,degree,other,scale,k=7,direction=1.,endpoint=1.,reuse=1.1,spacing_factor=1.):
    """Dictionary-order dynamic anchor routing; directed graph edge costs
    disfavor reversed progress along a reference segment at a crossing."""
    n=len(p);g=resample(guide,max(3.5/scale,2.)*spacing_factor);k=min(k,n)
    D,I=cKDTree(p).query(g,k=k);I=np.asarray(I).reshape(len(g),k);D=np.asarray(D).reshape(len(g),k)
    costs=(D[0]*scale)**2*.16+endpoint*((degree[I[0]]>=3)*.7+(other[I[0]]>0)*.5)
    mid=(p[rows]+p[cols])/2;direction_edges=unit(p[cols]-p[rows]);reused=((other[rows]>0)&(other[cols]>0)&(degree[rows]<3)&(degree[cols]<3)).astype(float)
    hist=[]
    for i in range(1,len(g)):
        a,b=g[i-1:i+1];dv=b-a;target=np.linalg.norm(dv)*scale
        deviation=seg_dist(mid,a,b)*scale
        # Geometric order is reference direction; never concatenate a nonexistent edge.
        align=np.maximum(0.,1-direction_edges@unit(dv))
        weight=lengths*scale*(1+.06*deviation**2+reuse*reused+direction*align)
        G=sparse.csr_matrix((weight,(rows,cols)),shape=(n,n))
        dist,pred=dijkstra(G,directed=True,indices=I[i-1],return_predecessors=True)
        tr=dist[:,I[i]];finite=np.isfinite(tr);eu=np.linalg.norm(p[I[i-1]][:,None]-p[I[i]][None,:],axis=2)*scale
        tr=np.where(finite,tr+.65*abs(eu-target),25+3*eu)
        tr+=np.where((eu<.1)&(target>2),target,0.)
        unary=(D[i]*scale)**2*.16+(other[I[i]]>0)*(degree[I[i]]<3)*1.3
        if i==len(g)-1:unary+=endpoint*((degree[I[i]]>=3)*.7+(other[I[i]]>0)*.5)
        z=costs[:,None]+tr+unary[None,:];best=np.argmin(z,0);costs=z[best,np.arange(k)];hist.append((best,pred,finite))
    j=int(np.argmin(costs));states=[j]
    for b,_,_ in reversed(hist):j=int(b[j]);states.append(j)
    states=states[::-1];path=[[int(I[0,states[0]])]]
    for i,(b,pred,finite)in enumerate(hist,1):
        q=int(I[i,states[i]]);v0=int(I[i-1,states[i-1]])
        if not finite[states[i-1],states[i]]:path.append([q]);continue
        z=q;seg=[z]
        while z!=v0 and len(seg)<=n:
            z=int(pred[states[i-1],z])
            if z<0:break
            seg.append(z)
        if z==v0:path[-1].extend(seg[::-1][1:])
        else:path.append([q])
    return [np.array(x,int)for x in path if x]

def score(parts,guide,p,degree,other,edt,mask,factor):
    if not parts:return dict(total=1e9,reason="no_route")
    points=np.vstack([p[x]for x in parts]);arc=sum(float(np.linalg.norm(np.diff(p[x],axis=0),axis=1).sum())for x in parts);guide_arc=float(np.linalg.norm(np.diff(guide,axis=0),axis=1).sum())
    edge=[tuple(sorted((int(a),int(b))))for x in parts for a,b in zip(x,x[1:])]
    repeat=(len(edge)-len(set(edge)))/max(1,len(edge))
    reused=sum(other[a]>0 and other[b]>0 and degree[a]<3 and degree[b]<3 for a,b in edge)/max(1,len(edge))
    # Ordered comparison; only a connected path is resampled continuously.
    # Gaps get a separate penalty, never filled with a line.
    if len(parts)==1:
        ordered=float(np.mean(np.linalg.norm(arc_sample(points)-arc_sample(guide),axis=1))*factor)
    else:
        ordered=float(cKDTree(points).query(guide)[0].mean()*factor)+2*(len(parts)-1)
    forward=float(cKDTree(points).query(guide)[0].mean()*factor);reverse=float(cKDTree(guide).query(points)[0].mean()*factor)
    ends=float(np.mean(np.linalg.norm(points[[0,-1]]-guide[[0,-1]],axis=1))*factor)
    unsupported=float(np.mean(cKDTree(points).query(guide)[0]*factor>4.5))
    # Endpoint direction uses an arc-length neighborhood, not a one-pixel direction.
    a=arc_sample(p[parts[0]],16);g=arc_sample(guide,16)
    t=unit(a[min(4,len(a)-1)]-a[0]);u=unit(g[4]-g[0])
    start_angle=float(np.degrees(np.arccos(np.clip(t@u,-1,1)))) if np.linalg.norm(t)>0 and np.linalg.norm(u)>0 else 90.
    # A local outer-ink endpoint cue. Backward support is a weak pen-start cue only:
    # broad stops and crossings may also have a large backward support.
    sx,sy=np.rint(a[0]).astype(int);radius=float(max(1,edt[sy,sx]));Y,X=np.mgrid[:mask.shape[0],:mask.shape[1]];v=np.stack([X-a[0,0],Y-a[0,1]],-1)
    proj=v@t;nrm=abs(v@np.array([-t[1],t[0]]))
    win=(abs(proj)<=2.5*radius)&(nrm<=1.25*radius);behind=float((mask&win&(proj<-.5*radius)).sum());ahead=float((mask&win&(proj>.5*radius)).sum())
    back=behind/max(1,behind+ahead)
    # Axial continuity at graph crossings: penalize strong local reversals
    # but preserve dictionary turns. A repeated edge has a separate penalty.
    turns=[]
    for x in parts:
        q=p[x]
        for j in range(1,len(q)-1):
            if degree[x[j]]>=3:
                aa=unit(q[j]-q[max(0,j-2)]);bb=unit(q[min(len(q)-1,j+2)]-q[j]);turns.append(float(max(0.,-aa@bb)))
    turn=float(np.mean(turns))if turns else 0.
    lr=abs(np.log(max(arc,1e-6)/max(guide_arc,1e-6)))
    total=.36*ordered+.16*(forward+reverse)+.18*ends+2.0*repeat+1.3*reused+.65*turn+.7*(start_angle/90)+.45*back+1.6*lr+1.2*unsupported+1.2*(len(parts)-1)
    return dict(total=float(total),start_degree=int(degree[parts[0][0]]),start_overlap=bool(other[parts[0][0]]>0),ordered_distance=ordered,guide_to_path=forward,path_to_guide=reverse,endpoint_error=ends,repeat_edge_fraction=repeat,other_edge_fraction=reused,crossing_backtrack=turn,start_angle_deg=start_angle,start_backward_ink_fraction=back,length_log_error=lr,unsupported=unsupported,gaps=len(parts)-1)

def review(mask,character,archive,offset=(0,0)):
    if character is None:return dict(status='review_no_label',strokes=[],baseline_unchanged=True)
    from .glyph_budget import WorkBudget,GlyphReview,mask_evidence
    budget=WorkBudget()
    try:
        budget.preflight(mask)
        roi=np.pad(np.asarray(mask,bool),1);sk=thin(roi);p,rows,cols,L,degree=graph(sk)
        budget.check('ordered_route_preflight','skeleton_nodes',len(p));budget.check('ordered_route_preflight','skeleton_edges',len(rows)//2)
        if not len(p):return dict(status='review_empty',strokes=[],baseline_unchanged=True,source_mask=mask_evidence(mask))
        _,_,factor=coord_norm(p);edt=ndi.distance_transform_edt(roi);templates=ordered_templates(str(archive),character)
        guides=align_guides(templates,p)
        attempts=sum(len(resample(g,max(3.5/factor,2.)*.8))*9*5 for g in guides)
        budget.check('ordered_route_preflight','retrace_node_work',attempts*len(p))
    except GlyphReview as e:
        return dict(status='review_budget',strokes=[],baseline_unchanged=True,review={**e.details,**mask_evidence(mask)})
    base=reconstruct_from_label(mask,character,archive,offset)
    idx={tuple(v):i for i,v in enumerate(p.tolist())};edges=set(zip(rows.tolist(),cols.tolist()));parts=[]
    for s in base['strokes']:
        parts.append([np.array([idx[(int(round(q['x_px']-offset[0]+1)),int(round(q['y_px']-offset[1]+1)))]for q in f],int)for f in s['fragments']])
    result=[]
    for i,(s,g)in enumerate(zip(base['strokes'],guides)):
        other=np.zeros(len(p),int)
        for j,z in enumerate(parts):
            if j!=i:
                for f in z:other[np.unique(f)]+=1
        options=[('existing',parts[i])]
        if len(g)>1 and len(p)>1:
            for k,da,ep,re,sp in [(7,.6,1.,1.1,1.),(7,2.,1.8,1.1,1.),(9,1.2,2.,2.,.8),(7,2.8,.6,.7,1.2)]:
                options.append((f'dir_{k}_{da}_{ep}_{re}_{sp}',directional_route(g,p,rows,cols,L,degree,other,factor,k,da,ep,re,sp)))
            if len(parts[i])==1:options.append(('reverse_diagnostic',[parts[i][0][::-1]]))
        candidate=[];seen=set()
        for name,z in options:
            key=path_key(z)
            if key in seen:continue
            seen.add(key)
            assert all((int(a),int(b))in edges for f in z for a,b in zip(f,f[1:]))
            a=score(z,g,p,degree,other,edt,roi,factor)
            if z and len(z[0])>=2:
                from .entry_geometry import entry_geometry
                # Use the actual observed pixel distance transform, no brush fit.
                # The cue proposes a paper-plane sharp apex only; it cannot
                # establish true direction or replace matched centerline.
                ps=[dict(position_px=(p[k]+np.array(offset)-1).tolist(),footprint_radius_px=float(edt[int(p[k,1]),int(p[k,0])])) for k in z[0]]
                cue=entry_geometry(np.asarray(mask,bool),ps,np.array(offset))
                a['entry_evidence']={k:v for k,v in cue.items()if k!='local_window'}
            candidate.append(dict(id=name,parts=[(p[q]+np.array(offset)-1).tolist()for q in z],edge_count=sum(max(0,len(q)-1)for q in z),**a))
        # Reversed candidate is shown but not used for dictionary-forward selection.
        ordered=sorted([z for z in candidate if z['id']!='reverse_diagnostic'],key=lambda z:(z['total'],z['id']!='existing'))
        best=ordered[0];runner=ordered[1]if len(ordered)>1 else None;base_candidate=next(z for z in candidate if z['id']=='existing')
        margin=None if runner is None else runner['total']-best['total']
        # Do not automatically assign if geometry/order remains ambiguous.
        bad=best['total']>=1e8 or best.get('repeat_edge_fraction',1)>.12 or best.get('unsupported',1)>.25 or best.get('start_angle_deg',180)>80 or best.get('gaps',1)>0
        change=best['id']!='existing'
        entry_ambiguous=best.get('entry_evidence',{}).get('status') in ('ambiguous_press_direction','guide_not_on_ink','no_downward_expansion','insufficient_ink')
        if bad or entry_ambiguous or (change and (margin is None or margin<.25 or base_candidate['total']-best['total']<.35)):
            status='unresolved'
        elif change:status='preferred_review_candidate'
        else:status='retain_existing'
        result.append(dict(stroke_index=i+1,status=status,best_id=best['id'],margin=margin,candidates=candidate,baseline_status=s['status'],entry_ambiguous=entry_ambiguous,guide=(g+np.array(offset)-1).tolist()))
    return dict(status='review',character=character,strokes=result,baseline=base,baseline_unchanged=True,source_skeleton_points=len(p),source_skeleton_edges=len(edges)//2,all_candidates_on_observed_graph=True,historical_order_observed=False)

def main():
    import argparse,json
    from pathlib import Path
    from .jpstroke import read_mask,bounding
    from .vector_match import Index
    from .combined_compare import CombinedIndex
    from .retrace_hypotheses import RetraceIndex
    from .segmentation import VectorScoreAdapter
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path);p.add_argument('output',type=Path);p.add_argument('--index-dir',type=Path,required=True);p.add_argument('--label-review',help='Explicit fixed-label diagnostic; never an automatic recognition result.');args=p.parse_args()
    arc=args.index_dir/'kanjivg.zip';_,m,_=read_mask(args.image,polarity='dark-ink')
    b=bounding(m,(0,0,m.shape[1],m.shape[0]))
    if b is None:raise ValueError('empty source ink')
    x,y,X,Y=b;crop=m[y:Y,x:X]
    if args.label_review:
        label=args.label_review;cs=[];mode='fixed_label_diagnostic'
    else:
        idx=Index.build(arc,args.index_dir/'vector_index.npz');r=VectorScoreAdapter(RetraceIndex(CombinedIndex(idx,args.index_dir/'aspect_features.npz'))).query(crop);cs=r.get('candidates',[]);label=cs[0]['char']if cs else None;mode='automatic_top_candidate_review'
    result=review(crop,label,arc,(x,y));result['recognition_mode']=mode;result['recognition_candidates']=cs[:5];result['recognition_confirmed']=False
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
