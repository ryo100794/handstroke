"""Review-only layout candidate for ruled vertical pages with marginal glosses.

Pixel classes partition the original mask. No template or character label enters
detection. Unruled/nonconforming pages explicitly return unchanged projection.
The candidate boxes are not substituted for default recognition.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from .jpstroke import segment,bounding,runs
ST=np.ones((3,3),bool)
def detect(mask):
 m=np.asarray(mask,bool);H,W=m.shape
 if max(H,W)>4096 or m.size>4_000_000:return {'status':'review_budget','boxes':[],'text':np.zeros_like(m),'rule':np.zeros_like(m),'gloss':np.zeros_like(m),'review':m.copy()}
 # Slanted rule detection: vote on source ink close to straight lines
 # across long axis; no image modification. Fixed small slope hypothesis set.
 def lines(q):
  H,W=q.shape
  y=np.arange(H);xs=np.arange(W);votes=[];slopes=np.linspace(-.035,.035,29)
  dil=ndi.maximum_filter1d(q.astype(np.uint8),size=3,axis=1)>0
  for slope in slopes:
   xx=np.rint(xs[None,:]+(y[:,None]-(H-1)/2)*slope).astype(int)
   valid=(xx>=0)&(xx<W);z=dil[y[:,None],np.clip(xx,0,W-1)]&valid
   votes.append(z.sum(0)/H)
  votes=np.asarray(votes);score=votes.max(0);selected=[]
  # Fixed minimum line support and separation; retain best slope hypothesis.
  for a,b in runs(score>.66,max_gap=2):
   if b-a>max(16,.06*W):continue
   c=a+int(np.argmax(score[a:b]));k=int(votes[:,c].argmax())
   selected.append((c,float(slopes[k]),float(score[c])))
  return selected
 vl=lines(m);hl=lines(m.T)
 # Retain consistent repeated pitch, unlike an accidental long column of
 # aligned glyph edges. No fixed number of rows or columns is supplied.
 cand=[c for c,_,_ in vl];options=[]
 for a in cand:
  for b in cand:
   period=b-a
   if not 24<=period<=W*.45:continue
   grid=np.arange(a-period*int(a//period),W,period)
   matched=[]
   for c in grid:
    nearest=min(vl,key=lambda z:abs(z[0]-c))
    if abs(nearest[0]-c)<=max(4,.08*period):matched.append(nearest)
   matched=list(dict.fromkeys(matched))
   score=len(matched)-.85*(len(grid)-len(matched))+.10*sum(z[2] for z in matched)
   options.append((score,len(matched),period,matched))
 if options:
  _,_,period,best=max(options,key=lambda z:z[:3])
  if len(best)>=3:vl=best
 vx=sorted(c for c,_,_ in vl)
 # Need multiple near-periodic interior rules; tiny edge fragments are not columns.
 xs=sorted(set([0,W]+vx));intervals=[(a,b) for a,b in zip(xs[:-1],xs[1:]) if b-a>=18]
 widths=np.array([b-a for a,b in intervals])
 if len(vx)<2 or len(intervals)<3 or not len(widths) or np.max(widths)>1.8*np.median(widths) or np.min(widths)<.50*np.median(widths):
  boxes=segment(m,orientation='vertical')
  covered=np.zeros_like(m)
  for x,y,X,Y in boxes:covered[y:Y,x:X]=True
  return dict(status='unruled_fallback',boxes=boxes,text=m&covered,rule=np.zeros_like(m),gloss=np.zeros_like(m),review=m&~covered,vertical_rules=vx)
 rule=np.zeros_like(m);yy,xx=np.indices(m.shape)
 for c,slope,_ in vl:rule|=m&(abs(xx-(c+slope*(yy-(H-1)/2)))<=2.5)
 for c,slope,_ in hl:rule|=m&(abs(yy-(c+slope*(xx-(W-1)/2)))<=2.5)
 remain=m&~rule
 core=np.zeros_like(m);gloss=np.zeros_like(m);P=[]
 for a,b in intervals:
  w=b-a;x=a+int(.20*w);X=b-int(.20*w)
  core[:,x:X]=True
  P.append(remain[:,x:X].sum(1))
  lab,n=ndi.label(remain[:,a:b],structure=ST)
  for j,sl in enumerate(ndi.find_objects(lab),1):
   if sl is None:continue
   sy,sx=sl;c=lab[sl]==j;ww=sx.stop-sx.start;hh=sy.stop-sy.start
   # Small marginal connected components are gloss candidates, not discarded.
   # Large strokes extending into margins remain in text candidates.
   center=(sx.start+sx.stop)/2
   marginal=center<.25*w or center>.75*w
   if marginal and ww<=.28*w and hh<=.60*w and int(c.sum())<=.065*w*w:
    gloss[sy,slice(a+sx.start,a+sx.stop)]|=c
 text_candidate=remain&~gloss
 prof=np.sum(np.asarray(P,float),axis=0);prof=ndi.gaussian_filter1d(prof,1.3)
 pitch=float(np.median(widths));peaks,_=find_peaks(prof,distance=max(4,int(.48*pitch)),prominence=max(2,.10*float(prof.max())))
 # Estimate rows from aligned peaks; adjacent peaks are separated by local
 # projection minima. Fall back when row pattern is too irregular.
 peaks=peaks[prof[peaks]>.12*prof.max()]
 if len(peaks)<2 or np.median(np.diff(peaks))<.42*pitch or np.median(np.diff(peaks))>1.2*pitch:
  return dict(status='ruled_review_no_pitch',boxes=[],text=np.zeros_like(m),rule=rule,gloss=gloss,review=text_candidate,vertical_rules=vx)
 cuts=[0]
 for a,b in zip(peaks[:-1],peaks[1:]):
  mid=(a+b)//2;lo=max(a+1,mid-int(.19*pitch));hi=min(b,mid+int(.19*pitch)+1)
  cuts.append(int(lo+np.argmin(prof[lo:hi])) if hi>lo else mid)
 cuts.append(H)
 boxes=[];covered=np.zeros_like(m)
 for a,b in reversed(intervals):
  for y,Y in zip(cuts[:-1],cuts[1:]):
   crop=text_candidate[y:Y,a:b]
   if not crop.any():continue
   # Require some central large-ink support, otherwise leave review.
   if int((crop&core[y:Y,a:b]).sum())<max(4,.018*(b-a)**2):continue
   q=bounding(text_candidate,(a,y,b,Y))
   if q is not None:
    boxes.append(q);x0,y0,X0,Y0=q;covered[y0:Y0,x0:X0]=True
 return dict(status='ruled_layout_candidate',boxes=boxes,text=text_candidate&covered,rule=rule,gloss=gloss,review=text_candidate&~covered,vertical_rules=vx,row_cuts=cuts,row_peaks=peaks.tolist(),column_bands=intervals)

def edge_row_review(r):
    """Flag candidate boxes in anomalously short terminal strips.

    A clipped real character can also be flagged. This is an additional review
    indication, never a filter or modification of the four source masks.
    """
    if r['status']!='ruled_layout_candidate':
        return []
    cuts=r['row_cuts']
    if len(cuts)<4:
        return []
    pitch=float(np.median(np.diff(cuts)[1:-1]))
    if pitch<=0:
        return []
    return [i for i,(x,y,X,Y) in enumerate(r['boxes'])
            if (cuts[1]-cuts[0]<.45*pitch and Y<=cuts[1])
            or (cuts[-1]-cuts[-2]<.45*pitch and y>=cuts[-2])]


def source_layout_review(mask,orientation='vertical'):
    """Persist disjoint source-space evidence; does not change actual segmentation."""
    from .glyph_budget import mask_evidence
    m=np.asarray(mask,bool)
    if orientation!='vertical':return dict(status='unsupported_orientation',used_for_recognition=False)
    if m.size>4_000_000 or max(m.shape)>4096:
        return dict(status='review_budget',source_shape_px=list(m.shape),limit_pixels=4_000_000,used_for_recognition=False)
    r=detect(m)
    names=('text','rule','gloss','review')
    assert np.array_equal(sum(r[k].astype(np.uint8) for k in names),m.astype(np.uint8))
    meta={k:r[k] for k in ('status','boxes','vertical_rules','row_cuts','row_peaks','column_bands') if k in r}
    return dict(meta,coordinates='original source pixel coordinates',used_for_recognition=False,
                used_for_ordered_reconstruction=False,source_ink_pixels=int(m.sum()),
                edge_row_review_indices=edge_row_review(r),
                edge_row_review_warning='Short terminal strips may contain clipped real glyphs. Keep all candidate boxes and ink; only flag for review.',
                partition_coverage=1.0,pixel_classes={k:mask_evidence(r[k]) for k in names},
                warning='Candidate layout only. Marginal and rule classes may contain actual glyph ink. Never discard or promote them automatically.')
