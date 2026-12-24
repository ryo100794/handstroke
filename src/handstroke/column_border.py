"""Conservative multiline strip edge exclusion for recognition diagnostics.
No ground-truth/reference glyph labels or stroke templates enter detection.
"""
import numpy as np
from scipy import ndimage as ndi

def clean_column(mask):
    m=np.asarray(mask,bool);H,W=m.shape
    if H<3*W:return m.copy(),{'status':'not_multiline_column','removed_ink':0,'components':[]}
    lab,n=ndi.label(m,np.ones((3,3),int));removed=np.zeros_like(m);parts=[]
    for i,b in enumerate(ndi.find_objects(lab),1):
        if b is None:continue
        ys,xs=b;h=ys.stop-ys.start;w=xs.stop-xs.start
        if h<1.5*W or w>.16*W or h<12*w:continue
        if min(xs.start,W-xs.stop)>.04*W:continue
        local=lab[b]==i
        if np.mean(local.any(axis=1))<.92:continue
        y,x=np.nonzero(local);cnt=np.bincount(y,minlength=h)
        rows=np.flatnonzero(cnt);cx=np.bincount(y,weights=x,minlength=h)[rows]/cnt[rows]
        a,z=np.polyfit(rows,cx,1);error=np.abs(cx-(a*rows+z))
        if abs(a)>.06 or np.quantile(error,.95)>max(1.5,.025*W):continue
        removed[b]|=local;parts.append(dict(box=[xs.start,ys.start,xs.stop,ys.stop],pixels=int(local.sum()),slope=float(a),error95=float(np.quantile(error,.95))))
    return m&~removed,dict(status='removed_detached_multiline_border' if parts else 'no_confirmed_border',removed_ink=int(removed.sum()),components=parts)
