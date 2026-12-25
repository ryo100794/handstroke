"""Non-destructive, review-only layout hypotheses from source grayscale and ink."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from .jpstroke import bounding
from .ruled_layout import detect
def axis_grid(gray,ink):
    """Detect one family of nearly regular faint dark straight ridges in gray."""
    q=np.asarray(gray,float); m=np.asarray(ink,bool)
    z=ndi.binary_dilation(m,iterations=2)
    l=ndi.shift(q,(0,3),order=0,mode='nearest');r=ndi.shift(q,(0,-3),order=0,mode='nearest')
    d=np.minimum(l,r)-q; valid=(~z).sum(0);score=((d>6)&~z).sum(0)/valid.clip(1)
    score[valid<.20*q.shape[0]]=0
    peaks,_=find_peaks(score,distance=8,prominence=.10,height=.25)
    # Bounded peak candidate count; fail closed rather than silently truncate.
    if len(peaks)>64:return None
    # Include edge peak if inside border neighborhood; regularity gate below.
    n=q.shape[1]; opts=[]
    for a in peaks:
      for b in peaks:
       p=b-a
       if not 20<=p<=n*.50:continue
       zgrid=np.arange(a%p,n,p); matched=[]
       for x in zgrid:
        nearest=int(peaks[np.argmin(abs(peaks-x))])
        if abs(nearest-x)<=max(3,.07*p):matched.append(nearest)
       matched=sorted(set(matched));missing=len(zgrid)-len(matched)
       if len(matched)<3 or missing>1:continue
       # Stronger regularity than mere dense isolated ridges.
       fit=len(matched)-1.2*missing+np.sum(score[matched])*.20
       opts.append((fit,float(p),matched))
    if not opts:return None
    _,pitch,sup=max(opts,key=lambda a:a[:2])
    # Linear fitted phase; observed peak positions remain primary.
    if len(sup)<3:return None
    a=sup[0];k=np.rint((np.array(sup)-a)/pitch);p,a=np.polyfit(k,sup,1)
    if p<20:return None
    grid=np.arange(a%p,n,p);cuts=[]
    for x in grid:
     v=int(peaks[np.argmin(abs(peaks-x))])
     cuts.append(v if abs(v-x)<=max(3,.07*p) else int(round(x)))
    # Add endpoints only when near expected grid; never infer partial glyph near edge as complete.
    if cuts[0]<=.20*p:cuts[0]=0
    elif cuts[0]>.80*p:cuts.insert(0,0)
    if n-cuts[-1]<=.20*p:cuts[-1]=n
    elif n-cuts[-1]>.80*p:cuts.append(n)
    if len(cuts)<3:return None
    return dict(cuts=sorted(set(cuts)),observed=sup,pitch=float(p),score=[float(score[x]) for x in sup],profile=score.tolist())

def contact_count(m,cells):
    # Count 4-neighbor ink adjacencies crossing unique cell ownership edges.
    owner=np.zeros_like(m,int)
    for i,(x,y,X,Y) in enumerate(cells,1):owner[y:Y,x:X]=i
    h=int((m[:,:-1]&m[:,1:]&(owner[:,:-1]!=owner[:,1:])).sum())
    v=int((m[:-1]&m[1:]&(owner[:-1]!=owner[1:])).sum())
    return dict(vertical_boundaries=h,horizontal_boundaries=v,total=h+v)

def candidates(mask,cells):
    # Partition the original foreground into the cell assignment and explicit residual.
    cover=np.zeros_like(mask,bool);boxes=[];kept=[]
    for x,y,X,Y in cells:
      z=bounding(mask,(x,y,X,Y))
      if z is not None:
        cover[y:Y,x:X]=True;boxes.append(z);kept.append((x,y,X,Y))
    return boxes,kept,mask&cover,mask&~cover

def faint_candidate(gray,mask):
    if mask.size>4_000_000 or max(mask.shape)>4096:return None
    x=axis_grid(gray,mask);y=axis_grid(gray.T,mask.T)
    if x is None or y is None or not .55<=x['pitch']/y['pitch']<=1.8:return None
    cells=[(a,c,b,d) for a,b in reversed(list(zip(x['cuts'][:-1],x['cuts'][1:]))) for c,d in zip(y['cuts'][:-1],y['cuts'][1:])]
    boxes,cells,covered,residual=candidates(mask,cells)
    return dict(status='faint_grid_candidate',boxes=boxes,cells=cells,assigned=covered,residual=residual,axis_x=x,axis_y=y,contact=contact_count(mask,cells))

def aligned_rows(mask):
    """Alternative row hypothesis for already detected dark-ruled pages."""
    if mask.size>4_000_000 or max(mask.shape)>4096:return None
    r=detect(mask)
    if r['status']!='ruled_layout_candidate':return None
    H,W=mask.shape; bands=r['column_bands']; text=r['text'];a,b=bands[0][0],bands[-1][1]
    # Strong horizontal frame near top/bottom, separate from body row peaks.
    proj=mask[:,a:b].mean(1); top=np.flatnonzero(proj[:max(5,H//10)]>.65);bot=np.flatnonzero(proj[-max(5,H//10):]>.65)
    if not len(top) or not len(bot):return None
    lo=int(top[-1]+1);hi=int(H-max(5,H//10)+bot[0])
    if hi<=lo:return None
    old_cuts=np.array(r['row_cuts']);delta=np.diff(old_cuts)
    widths=np.median([B-A for A,B in bands]);eligible=delta[(delta>.45*widths)&(delta<1.35*widths)]
    if not len(eligible):return None
    pitch=float(np.median(eligible))
    if not np.isfinite(pitch) or pitch<=0:return None
    n=int(round((hi-lo)/pitch))
    if not 3<=n<=50:return None
    spacing=(hi-lo)/n;cells=[];cuts_bycol=[]
    for A,B in reversed(bands):
      # Constrain each cut within +/- 15% of regular row pitch, optimizing
      # actual ink adjacency + distance from the shared row-grid prior.
      x=A+int(.17*(B-A));X=B-int(.17*(B-A));q=text[:,x:X]
      cuts=[lo]
      for j in range(1,n):
       center=lo+j*spacing;L=max(cuts[-1]+int(.50*spacing),int(center-.15*spacing));U=min(hi-int(.5*spacing),int(center+.15*spacing))
       cand=range(L,U+1)
       if not len(cand):return None
       def cost(y):
        adj=(q[y-1]&q[y]).sum();density=q[y].sum()+q[y-1].sum()
        return 4*adj+.3*density+.025*abs(y-center)**2
       cuts.append(min(cand,key=lambda y:(cost(y),abs(y-center),y)))
      cuts.append(hi);cuts_bycol.append(cuts)
      # Preserve first and last partial rows in the full source extent.
      extended=[0]+cuts[1:-1]+[H]
      cells.extend((A,y,B,Y) for y,Y in zip(extended[:-1],extended[1:]))
    boxes,cells,covered,residual=candidates(text,cells)
    # Do not regard excluded rule/gloss as discarded. Whole source mask is retained.
    full_cover=np.zeros_like(mask,bool)
    for x,y,X,Y in cells:full_cover[y:Y,x:X]=True
    return dict(status='aligned_rows_candidate',boxes=boxes,cells=cells,assigned=mask&full_cover,residual=mask&~full_cover,text=text,contact=contact_count(text,cells),full_contact=contact_count(mask,cells),cuts_bycol=cuts_bycol,shared_row_count=n)


def source_grid_review(image,mask,orientation='vertical',polarity='dark-ink'):
    """Layout-only evidence. No mask, recognition, or reconstruction is changed."""
    from .glyph_budget import mask_evidence
    m=np.asarray(mask,bool)
    common=dict(used_for_recognition=False,used_for_ordered_reconstruction=False,
                source_shape_px=list(m.shape),source_ink_pixels=int(m.sum()),
                coordinates='original source pixel coordinates')
    if orientation!='vertical' or polarity!='dark-ink':
        return dict(common,status='unsupported_orientation_or_polarity')
    if m.size>4_000_000 or max(m.shape)>4096:
        return dict(common,status='review_budget')
    gray=np.asarray(image.convert('L') if hasattr(image,'convert') else image)
    if gray.shape!=m.shape:raise ValueError('grayscale/mask shape mismatch')
    alternatives=[]
    for r in (faint_candidate(gray,m),aligned_rows(m)):
        if r is None:continue
        assert np.array_equal(r['assigned']|r['residual'],m) and not np.any(r['assigned']&r['residual'])
        keys=('status','boxes','cells','contact','full_contact','axis_x','axis_y','cuts_bycol','shared_row_count')
        v={k:r[k] for k in keys if k in r}
        v['partition_coverage']=1.;v['assigned_source_ink']=mask_evidence(r['assigned']);v['residual_source_ink']=mask_evidence(r['residual'])
        if 'text' in r:v['text_candidate_mask']=mask_evidence(r['text'])
        alternatives.append(v)
    return dict(common,status='grid_hypotheses' if alternatives else 'no_confident_grid',
                hypotheses=alternatives,warning='Review only: boundaries may cross real strokes. Source ink and all ordered/unassigned reconstruction remain unchanged.')
