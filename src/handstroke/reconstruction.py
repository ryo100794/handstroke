"""Ordered reconstruction from a *fixed* label and original ink.

Retrieval hypotheses are deliberately not accepted by this API. Each ordered
KanjiVG path is a guide, not output geometry. Only actual skeleton vertices
and adjacent skeleton edges are emitted; breaks remain separate fragments.
"""
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from .jpstroke import (N, thin, graph, coord_norm, norm_strokes, load_templates,
                       reconstruct_stroke, stroke_points, resample)

@lru_cache(maxsize=512)
def ordered_templates(archive, character):
    return tuple(load_templates(archive, character)[character])

def align_guides(templates,p):
    """Bounded affine fit to all observed ink, before any stroke assignment."""
    t=np.vstack(templates); lo=t.min(0); hi=t.max(0)
    span=np.maximum(hi-lo,1.)
    mid=(hi+lo)/2
    pl=p.min(0); ph=p.max(0); pc=(pl+ph)/2
    ps=np.maximum(ph-pl,1.)
    size=max(float(ps.max()),1.)
    iso=size/max(float(span.max()),1.)
    # Prevent amplification of nearly horizontal/vertical glyphs.
    target_scale=np.clip(ps/span,.65*iso,1.55*iso)
    templates=[(q-mid)*iso for q in templates]
    t=np.vstack([resample(q, max(size/100, .6)) for q in templates])
    tree=cKDTree(p)
    sparse_p=p[::max(1,len(p)//400)]
    def transform(q,v):
        sx,sy,hx,hy,tx,ty=v
        return q@np.array([[sx,hy],[hx,sy]])+pc+size*np.array([tx,ty])
    def objective(v):
        q=transform(t,v)
        a=tree.query(q)[0]
        b=cKDTree(q).query(sparse_p)[0]
        return (float(np.mean(a*a))+float(np.mean(b*b)))/size**2 + .0004*(v[2]**2+v[3]**2)
    starts=[np.array([1,1,0,0,0,0.]),np.r_[target_scale/iso,0,0,0,0]]
    bounds=[(.65,1.55),(.65,1.55),(-.25,.25),(-.25,.25),(-.12,.12),(-.12,.12)]
    candidates=starts[:]
    for start in starts:
        x=minimize(objective,start,method='Powell',bounds=bounds,options={'maxiter':20,'xtol':.002,'ftol':.0001})
        candidates.append(x.x)
    fit=min(candidates,key=objective)
    return [transform(q,fit) for q in templates]

def component_route(guide,p,rows,cols,lengths,degree,used,factor,components,parts,cost):
    """Recover endpoint anchor misassociation without joining disconnected ink.

    Only isolated endpoint-anchor fragments can be reassigned. Multiple
    substantial fragments remain gaps; original evidence is never connected
    with a synthetic edge. The alternative must explain the guide geometry.
    """
    if len(parts)<2:return parts,cost,None
    if sum(len(f)>1 for f in parts)!=1:return parts,cost,None
    main=next(f for f in parts if len(f)>1)
    cid=components[main[0]]
    j=np.flatnonzero(components==cid)
    take=(components[rows]==cid)&(components[cols]==cid)
    index=np.full(len(p),-1);index[j]=np.arange(len(j))
    q,c=reconstruct_stroke(guide,p[j],index[rows[take]],index[cols[take]],
                           lengths[take],degree[j],used[j],factor)
    if len(q)!=1 or len(q[0])<2:return parts,cost,None
    q=j[q[0]]
    # Reassign singleton anchors only if the continuous observed route itself
    # reaches the dictionary start/end and explains the whole guide.
    route=p[q];tree=cKDTree(route)
    d=tree.query(guide)[0]*factor
    e=np.linalg.norm(route[[0,-1]]-guide[[0,-1]],axis=1)*factor
    expected=float(np.linalg.norm(np.diff(guide,axis=0),axis=1).sum())
    arc=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
    reverse=cKDTree(guide).query(route)[0]*factor
    record=dict(component=int(cid),candidate_endpoints_normalized_px=e.tolist(),
                candidate_unsupported_fraction=float(np.mean(d>4.5)),
                candidate_mean_residual=float(d.mean()),candidate_reverse_mean=float(reverse.mean()),
                candidate_length_ratio=arc/max(expected,1e-9),
                removed_isolated_anchors=sum(len(f)==1 for f in parts))
    # Keep true breaks and suspicious detours explicit.
    if (max(e)<=6 and np.mean(d>4.5)<=.10 and d.mean()<=4.5
        and reverse.mean()<=4.5 and .60<=arc/max(expected,1e-9)<=1.50):
        return [q],c,{**record,'selected':True}
    return parts,cost,{**record,'selected':False}

def reconstruct_from_label(mask, character, archive, offset=(0,0),
                           vmax=140., vmin_ratio=.12, start_time=0.):
    """Independent of any retrieval vectorization, path count or path order."""
    roi=np.pad(np.asarray(mask,dtype=bool),1)
    sk=thin(roi)
    if not sk.any():
        raise ValueError("empty glyph skeleton")
    p,rows,cols, lengths,degree=graph(sk)
    _,center,factor=coord_norm(p)
    guide_templates=align_guides(ordered_templates(str(archive),character),p)
    edt=ndi.distance_transform_edt(roi)
    junction_tree=cKDTree(p[degree>=3]) if np.any(degree>=3) else None
    tree=cKDTree(p)
    _,components=connected_components(csr_matrix((lengths,(rows,cols)),shape=(len(p),len(p))))
    used=np.zeros(len(p),int)
    ref=max(1.,float(np.percentile(2*edt[sk],95)))
    edge_use={}
    strokes=[]; time=float(start_time)
    # Both vertices and edges are preserved as an independent audit.
    edges=set(zip(rows.tolist(),cols.tolist()))
    for i,t in enumerate(guide_templates,1):
        guide=t
        parts,cost=reconstruct_stroke(guide,p,rows,cols,lengths,degree,used,factor)
        parts,cost,component_diagnostic=component_route(guide,p,rows,cols,lengths,degree,used,factor,components,parts,cost)
        # Report unsupported guide regions; disconnected anchors stay gaps.
        near=tree.query(guide)[0]*factor
        matched=np.vstack([p[f] for f in parts]) if parts else np.empty((0,2))
        residual=float(cKDTree(matched).query(guide)[0].mean()*factor) if len(matched) else float(N)
        unsupported=float(np.mean(near>4.5))
        # Reject implausible whole-path attribution, rather than drawing
        # missing ink or pretending a tiny unrelated vertex is a full stroke.
        arc=sum(float(np.linalg.norm(np.diff(p[f],axis=0),axis=1).sum()) for f in parts)
        expected=float(np.linalg.norm(np.diff(guide,axis=0),axis=1).sum())
        if unsupported>.5 or (expected>2 and arc<.20*expected):
            parts=[]
        repeat=0; count=0; same_stroke=set()
        for frag in parts:
            for a,b in zip(frag[:-1],frag[1:]):
                a,b=int(a),int(b)
                assert (a,b) in edges, "route left skeleton"
                k=(min(a,b),max(a,b))
                count+=1;repeat+=int(k in edge_use or k in same_stroke)
                same_stroke.add(k)
            used[np.unique(frag)]+=1
        for k in same_stroke:edge_use[k]=edge_use.get(k,0)+1
        pts,time=stroke_points(parts,p,edt,(offset[0]-1,offset[1]-1),factor,
                               ref,vmax,vmin_ratio,time,junction_tree)
        gap=max(0,len(parts)-1)
        status=('review_missing' if not parts else 'review_gap' if gap else
                'review_geometry' if residual>4.5 or unsupported>.10 or
                repeat/max(1,count)>.20 else 'provisional')
        strokes.append(dict(stroke_index=i,stroke_id=f"U+{ord(character):04X}-s{i}",
                            fragments=pts,gap_count=gap,status=status,component_diagnostic=component_diagnostic,
                            route_score=round(cost,5),
                            template_residual_normalized_px=round(residual,5),
                            guide_unsupported_fraction=round(unsupported,5),
                            reused_edge_fraction=round(repeat/max(1,count),5),
                            path_length_px=round(arc if parts else 0.,5)))
        time+=.08
    from .residual_trace import trace_remaining, vanished_ink_components
    unassigned,evidence=trace_remaining(p,rows,cols,used,edge_use,edt,(offset[0]-1,offset[1]-1),ref)
    vanished=vanished_ink_components(roi,sk,(offset[0]-1,offset[1]-1))
    cov=float(np.mean(used>0))
    status='provisional' if cov>=.7 and all(s['status']=='provisional' for s in strokes) else 'review'
    return dict(character=character,method='fixed_label_original_skeleton',
                status=status,strokes=strokes,dictionary_strokes=len(strokes),
                unassigned_paths=unassigned,unassigned_ink_components=vanished,geometry_evidence=evidence,
                supported_strokes=sum(bool(s['fragments']) for s in strokes),
                skeleton_coverage=round(cov,5),skeleton_pixel_count=len(p),
                skeleton_used_pixel_count=int(np.count_nonzero(used)),
                shared_edges=sum(c>1 for c in edge_use.values()),
                skeleton_edge_count=len(edges)//2,
                pressure_is_relative_estimate=True,speed_and_time_are_synthetic=True,
                historical_order_observed=False)
