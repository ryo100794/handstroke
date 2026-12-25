"""Exploratory unruled flow segmentation, source ink immutable."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from .cluster_layout import components,wquant

def working_ink(image,m,mode='contrast'):
    g=np.asarray(image.convert('L'),np.float32);h,w=m.shape
    # Large paper/background transitions are excluded only from proposing
    # boundaries. Local contrast is measured in grey, not assumed semantic.
    radius=max(9,round(min(h,w)*.035)); bg=ndi.grey_closing(g,size=(radius,radius));delta=bg-g
    z=delta[m]; med=float(np.median(z)) if len(z) else 0
    cut=max(8,min(30,med*.22))
    q=m.copy() if mode=='raw' else m&(delta>=cut)
    l,n=ndi.label(q,np.ones((3,3),bool));counts=np.bincount(l.ravel());omit=[]
    for i,s in enumerate(ndi.find_objects(l),1):
        y,x=s;dx=x.stop-x.start;dy=y.stop-y.start
        if (dx>.60*w and dy>.60*h) or ((dx>.45*w or dy>.45*h) and (x.start<.07*w or x.stop>.93*w or y.start<.07*h or y.stop>.93*h)):omit.append(i)
    q &= ~np.isin(l,omit);l,n=ndi.label(q,np.ones((3,3),bool));counts=np.bincount(l.ravel());q &= counts[l]>=3
    # Weak, dark local marks outside Otsu foreground are retained only as review.
    weak=(delta>=max(10,cut))&~m&(g<np.median(g)-8)
    return q,weak,dict(local_threshold=cut,removed_from_proposal=int((m&~q).sum()),weak_review_pixels=int(weak.sum()),excluded_long_components=len(omit))

def x_columns(q):
    h,w=q.shape;l,c=components(q)
    if c is None:return None
    valid=[z for z in c if 5<=z['w']<=w*.18 and z['h']>=5 and z['area']>=10]
    if len(valid)<5:return None
    sc=wquant([c['w'] for c in valid],[np.sqrt(c['area'])for c in valid],.65);sc=float(np.clip(sc,12,w*.16))
    p=ndi.gaussian_filter1d(q.sum(0).astype(float),max(2,sc*.23))
    peaks,_=find_peaks(np.r_[0,p,0],distance=max(7,round(sc*.9)),prominence=.045*p.max(),height=.10*p.max());peaks=peaks-1
    peaks=peaks[(peaks>=0)&(peaks<w)]
    if not len(peaks) or len(peaks)>64:return None
    # Merge peaks closer than one estimated component width. Distinct columns
    # remain separated; valleys select cuts with actual ink-contact cost.
    cuts=[0];a=q.T
    for x,y in zip(peaks[:-1],peaks[1:]):
        mid=(x+y)/2;d=y-x;lo=max(x+1,int(mid-.28*d));hi=min(y,int(mid+.28*d))
        cut=min(range(lo,hi+1),key=lambda k:(float((a[k-1]&a[k]).sum())*4+.25*(a[k-1].sum()+a[k].sum())+.02*(k-mid)**2,k))
        cuts.append(cut)
    cuts.append(w)
    return peaks.tolist(),cuts,sc

def row_boxes(q,width,mode='flow'):
    # y profiles on a single column, DP over variable length candidates.
    rows=q.sum(1);yy=np.flatnonzero(rows)
    if len(yy)<4:return [],None
    start,end=int(yy.min()),int(yy.max()+1)
    l,cs=components(q)
    if cs is None:return [],None
    val=[c for c in cs if max(4,width*.17)<=c['h']<=width*1.45 and c['w']>=3 and c['area']>=10]
    # Size from component statistic, not giant connected calligraphy chain.
    pitch=wquant([c['h'] for c in val],[np.sqrt(c['area'])for c in val],.64) if val else width*.65
    pitch=float(np.clip(pitch*1.20,max(8,width*.35),max(12,width*1.05)))
    active=rows>0
    # Direct projection runs joined only by short gaps; used as ablation.
    y=np.flatnonzero(np.diff(np.r_[False,active,False]))
    runs=list(zip(y[::2],y[1::2]));groups=[]
    for a,b in runs:
        if groups and a-groups[-1][1]<=max(1,pitch*.10):groups[-1]=(groups[-1][0],b)
        else:groups.append((int(a),int(b)))
    if mode=='runs':return groups,pitch
    # Candidate cut at every 2 rows + run boundaries and local minima.
    step=max(1,int(pitch/24));cuts=sorted(set([start,end]+list(range(start,end+1,step))+[int(k) for u,v in groups for k in (u,v)]))
    cuts=np.array([x for x in cuts if start<=x<=end]); n=len(cuts)
    if n>1800:return [],pitch
    pref=np.r_[0,np.cumsum(rows)]; maxrow=max(1,np.quantile(rows[rows>0],.80)); minl=max(3,pitch*.27);maxl=pitch*2.05
    # Cut penalties favor true gaps, avoid cutting observed connected strokes.
    contact=np.r_[0,(q[1:]&q[:-1]).sum(1),0]; cutcost=(1.25*contact+.15*np.r_[0,rows]).astype(float)/maxrow
    costs=np.full(n,np.inf);prev=np.full(n,-1,int);costs[0]=0
    for j in range(1,n):
        b=cuts[j];left=np.searchsorted(cuts,b-maxl,side='left');right=np.searchsorted(cuts,b-minl,side='right')
        for i in range(left,min(j,right)):
            a=cuts[i];ink=pref[b]-pref[a]
            if ink==0:cost=.03+.14*(b-a)/pitch
            else:
                active_rows=np.count_nonzero(rows[a:b]); frac=(b-a)/pitch
                if active_rows<2:continue
                # Modest height prior, not fixed equal grid; cost for excessive
                # internal blank space discourages merging spaced glyphs.
                cost=.33+1.12*(np.log(max(.22,frac)))**2+.45*(1-active_rows/(b-a)) + (cutcost[b] if j<n-1 else 0)
                if ink<max(4,.035*maxrow*pitch):cost+=.8
            t=costs[i]+cost
            if t<costs[j]-1e-12:costs[j]=t;prev[j]=i
    if prev[-1]<0:return groups,pitch
    j=n-1; out=[]
    while j>0:
        i=prev[j];a,b=cuts[i],cuts[j]
        if pref[b]>pref[a]:out.append((int(a),int(b)))
        j=i
    return out[::-1],pitch

def flow_proposal(image,m,mode='flow',ink_mode='contrast'):
    m=np.asarray(m,bool);h,w=m.shape
    if m.size>4_000_000 or max(m.shape)>4096:return None
    q,weak,meta=working_ink(image,m,ink_mode); x=x_columns(q)
    if x is None:return None
    peaks,cuts,sc=x; owner=np.zeros(m.shape,np.int32); boxes=[];cells=[];pitches=[]
    for k in range(len(peaks)-1,-1,-1):
        a,b=cuts[k:k+2];col=q[:,a:b]; rows,pitch=row_boxes(col,min(b-a,max(sc,1.3*sc)),mode)
        pitches.append(pitch)
        for y,Y in rows:
            yy,xx=np.nonzero(col[y:Y])
            if len(xx)<3:continue
            box=[int(a+xx.min()),int(y+yy.min()),int(a+xx.max()+1),int(y+yy.max()+1)]
            if len(boxes)>=256:return None
            boxes.append(box);cells.append([int(a),int(y),int(b),int(Y)])
            owner[y:Y,a:b][q[y:Y,a:b]]=len(boxes)
    return dict(boxes=boxes,cells=cells,owner=owner,working=q,weak=weak,source=m,meta=meta,columns=peaks,scale=sc,pitches=pitches)

def _fragment_audit(m,owner):
    assigned=owner>0;l,n=ndi.label(m,np.ones((3,3),bool))
    pairs=np.unique(np.stack([l[assigned],owner[assigned]],axis=1),axis=0)
    cnt=np.bincount(pairs[:,0],minlength=n+1) if len(pairs) else np.zeros(n+1,int)
    cross=0;residual_cross=0
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        ya=slice(0,m.shape[0]-dy);yb=slice(dy,m.shape[0]);xa=slice(max(0,-dx),m.shape[1]-max(0,dx));xb=slice(max(0,dx),m.shape[1]-max(0,-dx))
        a=owner[ya,xa];b=owner[yb,xb];fa=m[ya,xa];fb=m[yb,xb]
        cross+=int(((a>0)&(b>0)&(a!=b)).sum())
        residual_cross+=int((fa&fb&((a>0)!=(b>0))).sum())
    return dict(source_components=int(n),connected_source_components_split_between_owners=int((cnt>1).sum()),source_foreground_adjacencies_between_owners=cross,source_foreground_adjacencies_to_residual=residual_cross,historical_pen_lift_inferred=False)

def source_flow_review(image,mask,orientation='vertical',polarity='dark-ink'):
    """Opt-in unruled layout hypotheses; never alter source recognition/order."""
    from .glyph_budget import mask_evidence
    from .ruled_layout import detect
    from .slanted_layout import boundary_skeleton_audit
    m=np.asarray(mask,bool)
    common=dict(used_for_recognition=False,used_for_ordered_reconstruction=False,source_ink_pixels=int(m.sum()),coordinates='original source pixels; cell masks use cell origin')
    if orientation!='vertical' or polarity!='dark-ink':return dict(common,status='unsupported_orientation_or_polarity')
    if m.size>4_000_000 or max(m.shape)>4096:return dict(common,status='review_budget')
    source=mask_evidence(m);ruled=detect(m)
    if ruled['status']=='ruled_layout_candidate' and len(ruled.get('vertical_rules',[]))>=3 and len(ruled.get('row_cuts',[]))>=4:
        return dict(common,status='ruled_layout_use_existing_review',source=source,unassigned_source=source,source_partition_coverage=1.0)
    hypotheses=[]
    for mode in ('flow','runs'):
        r=flow_proposal(image,m,mode,'contrast')
        if r is None:continue
        o=r['owner'];a=o>0;res=m&~a;assert not np.any(a&~m);assert np.array_equal(a|res,m);assert not np.any(a&res)
        cs=[]
        for i,(x,y,X,Y) in enumerate(r['cells'],1):
            cs.append(dict(cell=[x,y,X,Y],box=r['boxes'][i-1],source_ink=mask_evidence(o[y:Y,x:X]==i)))
        assert sum(c['source_ink']['mask_ink_pixels']for c in cs)==int(a.sum())
        assert not np.any(r['weak']&m)
        hypotheses.append(dict(mode=mode,boxes=r['boxes'],cells=cs,assigned_source=mask_evidence(a),unassigned_source=mask_evidence(res),source_partition_coverage=1.0,
            weak_contrast_outside_source=mask_evidence(r['weak']),weak_contrast_not_promoted=True,
            scale=r['scale'],columns=r['columns'],pitches=r['pitches'],meta=r['meta'],
            fragments=_fragment_audit(m,o),source_skeleton=boundary_skeleton_audit(m,o)))
    if not hypotheses:return dict(common,status='no_confident_flow',source=source,unassigned_source=source,source_partition_coverage=1.0)
    return dict(common,status='unruled_flow_hypotheses',source=source,hypotheses=hypotheses,
        warning='Review only. Candidate cuts may split a connected true stroke; all observed ink remains in assigned/unassigned source. Weak contrast may be background, and is never a confirmed stroke. No historical pen order or automatic character identification inferred.')
