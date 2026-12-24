"""Conservative detection of closed printed panels around brush manuscript facsimiles.

No character identities, template geometry or expected character counts enter
this process. Open/ambiguous borders and small character-internal holes are
intentionally left unchanged. Work-coordinate transforms are explicit.
"""
import math
import numpy as np
from scipy import ndimage as ndi

def _edge(rows,vals):
    """Robust line fit to a large hole's boundary, downweight strokes touching it."""
    rows=np.asarray(rows,float);vals=np.asarray(vals,float)
    ok=np.ones(len(rows),bool)
    if len(rows)<10:return None
    for _ in range(6):
        if ok.sum()<.60*len(rows):return None
        a,b=np.polyfit(rows[ok],vals[ok],1)
        err=vals-(a*rows+b)
        mid=np.median(err[ok])
        mad=np.median(np.abs(err[ok]-mid))
        ok=np.abs(err-mid)<=max(2.,4*mad)
    if ok.mean()<.65 or abs(a)>.09:return None
    err=vals-(a*rows+b)
    # Move outward half a pixel from estimated first background pixel;
    # never move line deeper than the typical observed background boundary.
    return float(a),float(b),float(ok.mean())

def _edges(hole):
    yy,xx=np.nonzero(hole);y0,y1=yy.min(),yy.max();x0,x1=xx.min(),xx.max()
    H,W=hole.shape
    left=np.full(H,W);right=np.full(H,-1);top=np.full(W,H);bot=np.full(W,-1)
    np.minimum.at(left,yy,xx);np.maximum.at(right,yy,xx)
    np.minimum.at(top,xx,yy);np.maximum.at(bot,xx,yy)
    # Exclude corners where slight rotation/perspective changes which side is
    # hit. Use only the large hole, never an expected glyph segmentation.
    r=np.arange(y0+max(4,round(.04*(y1-y0))),y1-max(4,round(.04*(y1-y0)))+1)
    c=np.arange(x0+max(4,round(.04*(x1-x0))),x1-max(4,round(.04*(x1-x0)))+1)
    r=r[(left[r]<W)&(right[r]>=0)];c=c[(top[c]<H)&(bot[c]>=0)]
    return [_edge(c,top[c]),_edge(c,bot[c]),_edge(r,left[r]),_edge(r,right[r])]

def _corner(h,v):
    a,b,_=h;c,d,_=v;x=(c*b+d)/(1-a*c)
    return [float(x),float(a*x+b)]

def _run_lengths(a):
    x=np.r_[False,a,False].astype(int);b=np.flatnonzero(np.diff(x))
    return b[1::2]-b[::2]

def clean_page(mask,deskew=False):
    """Remove confirmed multiline closed panel rims; no recognized glyph labels.

    Coordinates remain in input pixels unless optional deskew succeeds; then
    working_to_source is a 2x3 affine transform on [x,y,1] vectors.
    """
    mask=np.asarray(mask,bool);H,W=mask.shape
    meta=dict(method='enclosed_panel_edge_fit',frames=[],status='unframed_or_ambiguous',removed_ink=0,rotation_deg=0.,source_shape=[H,W],working_to_source=[[1.,0.,0.],[0.,1.,0.]])
    # Complement with 4-connectivity is dual to 8-connected foreground.
    # A book gutter may be connected to a frame, but its large bounded
    # background cavities remain separately identifiable.
    bl,n=ndi.label(~mask,structure=ndi.generate_binary_structure(2,1))
    sizes=np.bincount(bl.ravel());objects=ndi.find_objects(bl)
    outside=set(np.unique(np.r_[bl[0],bl[-1],bl[:,0],bl[:,-1]]))
    fl,_=ndi.label(mask,structure=np.ones((3,3),int)); Y,X=np.ogrid[:H,:W]
    accepted=[];keep=np.zeros_like(mask);all_slopes=[]
    fsizes=np.bincount(fl.ravel());fobjects=ndi.find_objects(fl)
    # Evaluate only sizable fully enclosed regions, no string or labels.
    for idx in (np.flatnonzero(sizes>=.055*H*W)):
        if idx in outside or idx==0:continue
        y,x=objects[idx-1];h=y.stop-y.start;w=x.stop-x.start
        if h<.30*H or w<.19*W or sizes[idx]/max(1,h*w)<.48:continue
        if sizes[idx]/max(1,h*w)>.97:continue # empty rectangles
        edges=_edges(bl==idx)
        if any(e is None for e in edges):continue
        t,b,l,r=edges
        corners=[_corner(t,l),_corner(t,r),_corner(b,r),_corner(b,l)]
        # First/last background pixels approximate INNER frame boundary.
        # Allow subpixel fit noise but never erode the ink interior on purpose.
        dt=Y-(t[0]*X+t[1]);db=b[0]*X+b[1]-Y
        dl=X-(l[0]*Y+l[1]);dr=r[0]*Y+r[1]-X
        distance=np.minimum(np.minimum(dt,db),np.minimum(dl,dr))
        inside=distance>=.25
        core=distance>max(3.,.008*min(h,w))
        ink=mask&core
        if not ink.any():continue
        # A panel is not a solitary glyph such as 国, 口, or 因. Require
        # several distinct substantial ink components and separated bands.
        il,num=ndi.label(ink,structure=np.ones((3,3),int))
        cs=np.bincount(il.ravel());signif=np.flatnonzero(cs>=max(6,.00010*h*w));signif=signif[signif!=0]
        if len(signif)<6:continue
        sig=np.isin(il,signif);iy,ix=np.nonzero(sig)
        if np.ptp(ix)<.46*w or np.ptp(iy)<.46*h:continue
        gap_x=_run_lengths(~sig.any(0)[ix.min():ix.max()+1]);gap_y=_run_lengths(~sig.any(1)[iy.min():iy.max()+1])
        separated=(gap_x>=max(3,.012*w)).sum()+(gap_y>=max(3,.012*h)).sum()
        # At least two distinct blank separators, with broad spatial support.
        if separated<2:continue
        if ink.sum()/max(1,core.sum())>.60 or ink.sum()/max(1,core.sum())<.022:continue
        # Do not discard whole frame-connected components: interiors of
        # any ink connected to the border are explicitly preserved. The
        # subpixel contact with frame is not observable, so report ambiguity.
        edge_width=max(3.,.006*min(h,w))
        rim=(distance<=edge_width)&(distance>-max(5.,.018*min(h,w)))
        # Edge components reach the geometric exterior, unlike a brush dot
        # lying just near the frame. Retain such near-edge detached dots.
        exterior=(distance<-.75)&(distance>-max(7.,.025*min(h,w)))
        frame_labels=(set(np.unique(fl[exterior&mask])) & set(np.unique(fl[rim&mask])))-{0}
        contact=(frame_labels & set(np.unique(fl[ink])))-{0}
        border_pixels=np.isin(fl,list(frame_labels))
        detached_labels=(set(np.unique(fl[inside&mask]))-{0})-frame_labels
        # A second thin line can be disconnected from the thicker printed
        # rim. Require collective aligned support before removing disconnected
        # fragments, and never cut a detached component extending into text.
        fragments=set()
        for side,side_len in [(dt,w),(db,w),(dl,h),(dr,h)]:
            ids=(set(np.unique(fl[mask & (np.abs(side)<edge_width+2) & (distance>-(edge_width+2))]))-{0})-frame_labels
            line_ids=[];support=0
            for fj in ids:
                fy,fx=fobjects[fj-1]
                fmask=fl[fy,fx]==fj
                v=side[fy,fx] if side.shape==(H,W) else np.broadcast_to(side,(H,W))[fy,fx]
                vals=v[fmask]
                if not len(vals) or np.max(np.abs(vals))>edge_width+3:continue
                tangent=(fx.stop-fx.start) if side is dt or side is db else fy.stop-fy.start
                if tangent<max(4,.025*side_len):continue
                line_ids.append(fj);support+=tangent
            if support>=.25*side_len:fragments.update(line_ids)
        detached=np.isin(fl,list(detached_labels-fragments))
        # Widen the boundary cut only on identified rim components. Where
        # a stroke enters the panel, retain the local contact neighborhood,
        # not the entire frame component. Any true overlapping ink at the
        # contact remains observationally ambiguous.
        protected=np.zeros_like(mask)
        if contact:
            entering=mask&np.isin(fl,list(contact))&(distance>edge_width)&(distance<=edge_width+4)
            protected=ndi.binary_dilation(entering,iterations=math.ceil(edge_width+3))
        inside=(inside&~(border_pixels&(distance<=edge_width))&~np.isin(fl,list(fragments))) | (protected&border_pixels&(distance>=-.75)) | detached
        keep|=inside
        accepted.append(dict(corners_px=corners,edge_inlier_fraction=[e[2] for e in edges],enclosed_background_pixels=int(sizes[idx]),touching_components=len(contact),detached_rim_fragments=len(fragments),interior_significant_components=int(len(signif)),gap_evidence_count=int(separated)))
        all_slopes.extend([t[0],b[0],-l[0],-r[0]])
    if not accepted:return mask.copy(),meta
    out=mask&keep
    # This gate is deliberately conservative when only one inner rectangle
    # might be present amongst unrelated handwritten content.
    if out.sum()<.48*mask.sum():
        meta['status']='ambiguous_coverage';return mask.copy(),meta
    # Additional safeguard: if a sizable original ink component outside all
    # accepted panels has a compact, non-border-like shape, don't drop it.
    outside_ink=mask&~keep
    fs=np.bincount(fl.ravel());fo=ndi.find_objects(fl)
    for j in np.unique(fl[outside_ink]):
        if not j:continue
        y,x=fo[j-1];h=y.stop-y.start;w=x.stop-x.start
        if fs[j]<max(20,.0007*H*W) or h<.015*H or w<.015*W:continue
        # A side note or glyph outside panel is not a frame. Do not silently
        # remove it: retain it as separate ink, with ambiguity flag.
        if .20 < fs[j]/max(1,h*w) and h<.30*H and w<.30*W:
            if (out[y,x]&(fl[y,x]==j)).sum()==0:
                out[y,x]|=(fl[y,x]==j)
                meta.setdefault('ancillary_boxes_px',[]).append([x.start,y.start,x.stop,y.stop])
                meta.setdefault('outside_compact_components_preserved',0)
                meta['outside_compact_components_preserved']+=1
    meta['frames']=accepted;meta['status']='removed_with_contact_review' if any(x['touching_components'] for x in accepted) else 'removed'
    meta['removed_ink']=int(mask.sum()-out.sum())
    if deskew and len(all_slopes)>=4:
        theta=float(np.degrees(np.arctan(np.median(all_slopes))))
        dev=float(np.max(np.abs(np.degrees(np.arctan(all_slopes))-theta)))
        if abs(theta)>=.15 and dev<=1.5:
            rad=math.radians(theta);c,s=math.cos(rad),math.sin(rad)
            center=np.array([(W-1)/2,(H-1)/2])
            A=np.array([[c,-s],[s,c]]);offset=center-A@center
            rotated=ndi.affine_transform(out,A[::-1,::-1],offset[::-1],order=0,mode='constant',cval=0,prefilter=False)
            if .985<=rotated.sum()/max(1,out.sum())<=1.015:
                out=rotated.astype(bool);meta['rotation_deg']=theta;meta['working_to_source']=np.column_stack([A,offset]).tolist()
    return out,meta

def panel_line_bounds(mask,orientation):
    """Find supported low-ink valleys in merged text lines after frame cleanup.

    This is a segmentation proposal, not ink deletion: every pixel remains
    eligible in one of the returned half-open intervals. A cut requires
    adequate width and repeated separated ink bands on BOTH sides.
    """
    from .jpstroke import runs
    if orientation not in ('horizontal','vertical'):raise ValueError('invalid orientation')
    a=np.asarray(mask,bool) if orientation=='horizontal' else np.asarray(mask,bool).T
    # a.shape = (axis separating lines, inside-line direction)
    axis_len,depth=a.shape
    groups=runs(a.any(1),max_gap=max(2,round(.012*min(a.shape))))
    lab,n=ndi.label(a,structure=np.ones((3,3),int));sizes=np.bincount(lab.ravel());obj=ndi.find_objects(lab)
    eligible=[]
    for j,(rr,cc) in enumerate(obj,1):
        if sizes[j]<max(10,.0002*a.size):continue
        h=rr.stop-rr.start;w=cc.stop-cc.start
        if .02*axis_len<h<.50*axis_len and .01*depth<w<.45*depth:
            eligible.append(h)
    if len(eligible)<6:return groups,dict(status='insufficient_scale_evidence',cuts=[])
    nominal=float(np.quantile(eligible,.78))
    p=ndi.gaussian_filter1d(a.sum(1).astype(float),max(.8,nominal*.014))
    minwidth=max(4,round(.58*nominal));cuts=[]
    def split(lo,hi):
        if hi-lo<1.85*nominal:return [(lo,hi)]
        opts=[]
        for k in range(lo+minwidth,hi-minwidth):
            lpeak=float(p[max(lo,k-round(nominal)):k].max(initial=0))
            rpeak=float(p[k:min(hi,k+round(nominal))].max(initial=0))
            support=min(lpeak,rpeak)
            if support<=0 or p[k]>max(1,.12*support):continue
            # Both sides must have repeated groups on the reading axis.
            # Robust presence excludes tiny residual frame flecks.
            def bands(z):
                active=z.sum(0)>max(1,round(.018*z.shape[0]))
                return sum(e-s>=max(3,.025*depth) for s,e in runs(active,max_gap=max(2,round(.012*depth))))
            L=a[lo:k];R=a[k:hi]
            if L.sum()<.16*(L.sum()+R.sum()) or R.sum()<.16*(L.sum()+R.sum()):continue
            if bands(L)<2 or bands(R)<2:continue
            opts.append((p[k]/support+.015*abs((k-lo)-(hi-k))/(hi-lo),k))
        if not opts:return [(lo,hi)]
        val,k=min(opts)
        cuts.append(dict(at=int(k),valley_ratio=float(val),nominal_px=nominal,adjacent_ink_pixels=int(a[k-1:k+1].sum()),crossing_review=bool(np.any(a[k-1]&a[k]))))
        return split(lo,k)+split(k,hi)
    out=[z for lo,hi in groups for z in split(lo,hi)]
    return out,dict(status='valley_proposals',nominal_px=nominal,cuts=cuts,projection_alternative=groups)
