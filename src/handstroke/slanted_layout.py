"""Geometric ridge/layout review; original ink never reclassified or healed."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from .jpstroke import bounding,thin,graph
def axis_slant(gray,mask,slopes=None):
    q=np.asarray(gray,float);m=np.asarray(mask,bool);H,W=q.shape
    if min(H,W)<24 or q.size>4_000_000 or max(q.shape)>4096:return None
    z=ndi.binary_dilation(m,iterations=2);left=ndi.shift(q,(0,3),order=0,mode='nearest');right=ndi.shift(q,(0,-3),order=0,mode='nearest')
    ridge=(np.minimum(left,right)-q)>6
    slopes=np.linspace(-.065,.065,17) if slopes is None else np.asarray(slopes,float)
    ymin=-(H-1)/2;ys=np.arange(H)[:,None]+ymin;xs=np.arange(W)[None,:]
    min_pitch=max(8,.03*min(H,W));winner=None
    for sl in slopes:
        xx=np.rint(xs+ys*sl).astype(np.int32);valid=(xx>=0)&(xx<W)
        xc=np.clip(xx,0,W-1);v=valid&~np.take_along_axis(z,xc,axis=1)
        n=v.sum(0);score=(np.take_along_axis(ridge,xc,axis=1)&v).sum(0)/n.clip(1)
        score[n<.20*H]=0
        peaks,_=find_peaks(score,distance=max(4,int(.4*min_pitch)),prominence=.10,height=.25)
        if len(peaks)<3 or len(peaks)>64:continue
        strong=peaks[score[peaks]>=.35]
        for a in peaks:
          for b in peaks:
           p=b-a
           if not min_pitch<=p<=W*.50:continue
           g=np.arange(a%p,W,p);matched=[]
           for x in g:
            near=int(peaks[np.argmin(abs(peaks-x))])
            if abs(near-x)<=max(2.0,.07*p):matched.append(near)
           matched=sorted(set(matched))
           if len(matched)<3 or matched[-1]-matched[0]<.50*W or np.mean(score[matched])<.35:continue
           missing=len(g)-len(matched)
           if missing>1:continue
           # Extra strong lines are evidence against a harmonic/subsampling alias.
           unused=len(set(strong)-set(matched))
           fit=(len(matched)-1.2*missing-.8*unused+.2*sum(score[matched]))
           rank=(fit,float(np.mean(score[matched])),len(matched),-abs(float(sl)),-float(p))
           if winner is None or rank>winner[0]:winner=(rank,p,matched,float(sl),score)
    if winner is None:return None
    _,p,sup,sl,score=winner
    k=np.rint((np.array(sup)-sup[0])/p);p,a=np.polyfit(k,sup,1)
    if p<min_pitch:return None
    g=np.arange(a%p,W,p);cuts=[];inferred=[]
    for x in g:
      near=int(sup[np.argmin(abs(np.asarray(sup)-x))])
      if abs(near-x)<=max(2,.07*p):cuts.append(near)
      else:cuts.append(int(round(x)));inferred.append(int(round(x)))
    if cuts[0]<=.20*p:cuts[0]=0
    elif cuts[0]>.80*p:cuts.insert(0,0)
    if W-cuts[-1]<=.20*p:cuts[-1]=W
    elif W-cuts[-1]>.80*p:cuts.append(W)
    cuts=sorted(set(cuts))
    if len(cuts)<3:return None
    return dict(cuts=cuts,observed=sup,inferred=inferred,pitch=float(p),slope=sl,support=[float(score[x]) for x in sup],profile=score.tolist())
def owner_contacts(m,owner):
    return {'x':int((m[:,:-1]&m[:,1:]&(owner[:,:-1]!=owner[:,1:])).sum()),
            'y':int((m[:-1]&m[1:]&(owner[:-1]!=owner[1:])).sum())}
def slanted_candidate(gray,mask):
    """Both axis families required. Single-axis experiments were rejected."""
    m=np.asarray(mask,bool);H,W=m.shape
    if m.size>4_000_000 or max(m.shape)>4096:return None
    x=axis_slant(gray,m);y=axis_slant(gray.T,m.T)
    if x is None or y is None or not .45<=x['pitch']/y['pitch']<=2.2:return None
    if (len(x['cuts'])-1)*(len(y['cuts'])-1)>256:return None
    yy,xx=np.indices(m.shape);owner=np.zeros(m.shape,np.int32);boxes=[]
    u=xx-x['slope']*(yy-(H-1)/2);v=yy-y['slope']*(xx-(W-1)/2)
    for a,b in reversed(list(zip(x['cuts'][:-1],x['cuts'][1:]))):
      for c,d in zip(y['cuts'][:-1],y['cuts'][1:]):
       q=m&(u>=a)&(u<b)&(v>=c)&(v<d)
       if not q.any():continue
       if np.any(q&(owner>0)):return None
       z=bounding(q,(0,0,W,H))
       if z is None:continue
       owner[q]=len(boxes)+1;boxes.append(z)
    assigned=m&(owner>0);residual=m&~assigned
    assert np.array_equal(assigned|residual,m) and not np.any(assigned&residual)
    return dict(status='slanted_both_candidate',boxes=boxes,owner=owner,assigned=assigned,residual=residual,axis_x=x,axis_y=y,contact=owner_contacts(m,owner))


def boundary_skeleton_audit(mask,owner,limit_pixels=250_000):
    """Observed full-page skeleton, not inferred stroke order or healing."""
    m=np.asarray(mask,bool)
    if m.size>limit_pixels:return dict(status='review_budget',limit_pixels=limit_pixels)
    pts,rs,cs,_,_=graph(thin(np.pad(m,1)))
    nodes=(pts-1).astype(int);label=owner[nodes[:,1],nodes[:,0]]
    unique=rs<cs;cross=unique&(label[rs]!=label[cs])
    total=int(cross.sum());pairs=list(zip(rs[cross][:200],cs[cross][:200]))
    return dict(status='observed_source_graph',nodes=len(nodes),edges=int(unique.sum()),
                unassigned_nodes=int((label==0).sum()),crossing_edges=total,
                crossing_edges_source_xy=[dict(a=nodes[a].tolist(),b=nodes[b].tolist(),owners=[int(label[a]),int(label[b])]) for a,b in pairs],
                reported_edges=len(pairs),truncated=total>len(pairs),historical_order_observed=False)


def source_slanted_review(image,mask,orientation='vertical',polarity='dark-ink'):
    from .glyph_budget import mask_evidence
    m=np.asarray(mask,bool);common=dict(used_for_recognition=False,used_for_ordered_reconstruction=False,
        coordinates='original source pixels; ownership masks local to boxes',source_ink_pixels=int(m.sum()))
    if orientation!='vertical' or polarity!='dark-ink':return dict(common,status='unsupported_orientation_or_polarity')
    if m.size>4_000_000 or max(m.shape)>4096:return dict(common,status='review_budget')
    g=np.asarray(image.convert('L') if hasattr(image,'convert') else image)
    if g.shape!=m.shape:raise ValueError('grayscale/mask shape mismatch')
    r=slanted_candidate(g,m)
    if r is None:return dict(common,status='no_confident_grid',hypotheses=[])
    # Actual source mask partition and crop-local ownership. Boxes can overlap
    # geometrically, but ownership masks never duplicate ink.
    per=[]
    for i,(x,y,X,Y) in enumerate(r['boxes'],1):
        q=r['owner'][y:Y,x:X]==i
        per.append(dict(box=[x,y,X,Y],ink=mask_evidence(q)))
    assert sum(z['ink']['mask_ink_pixels'] for z in per)==int(r['assigned'].sum())
    meta={k:r[k] for k in ('status','boxes','axis_x','axis_y','contact')}
    meta.update(cells=per,assigned_source_ink=mask_evidence(r['assigned']),
        residual_source_ink=mask_evidence(r['residual']),partition_coverage=1.0,
        skeleton_boundary_audit=boundary_skeleton_audit(m,r['owner']))
    return dict(common,status='slanted_grid_hypothesis',hypotheses=[meta],
        warning='Review only; possible real-stroke cuts and unassigned ink retained. Boundaries do not establish pen order. No recognition or reconstruction changes.')
