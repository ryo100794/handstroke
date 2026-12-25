"""Geometry-only variable row/column proposal; never change source mask."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from .jpstroke import bounding
ST=np.ones((3,3),bool)
def components(m):
 l,n=ndi.label(m,ST)
 if n>3000:return None,None
 sizes=np.bincount(l.ravel());out=[]
 for i,sl in enumerate(ndi.find_objects(l),1):
  y,x=sl;w=x.stop-x.start;h=y.stop-y.start
  out.append(dict(id=i,x=x.start,X=x.stop,y=y.start,Y=y.stop,w=w,h=h,area=int(sizes[i]),cx=(x.start+x.stop-1)/2,cy=(y.start+y.stop-1)/2))
 return l,out
def wquant(vals,areas,q):
 i=np.argsort(vals);v=np.asarray(vals)[i];a=np.asarray(areas)[i];return float(v[min(len(v)-1,int(np.searchsorted(np.cumsum(a),q*np.sum(a))))])
def seed_geometry(m):
 H,W=m.shape;l,cs=components(m)
 if cs is None:return None
 valid=[c for c in cs if c['h']<.4*H and c['w']<.4*W and c['area']>=3]
 if not valid:return None
 s=wquant([max(c['w'],c['h']) for c in valid],[c['area'] for c in valid],.70)
 if s<7 or s>min(H,W)*.6:return None
 # Long thin/fused border geometry excluded only from center-voting; all source
 # pixels remain available as explicit residual/candidate ownership.
 rules=[c['id'] for c in cs if max(c['w'],c['h'])>3.2*s and (min(c['w'],c['h'])<.25*s or max(c['w'],c['h'])/max(1,min(c['w'],c['h']))>5 or sum((c['x']<=2,c['y']<=2,c['X']>=W-2,c['Y']>=H-2))>=2)]
 # Connected margin/annotations small enough not to become centers.
 big=[c for c in cs if c['id'] not in rules and .42*s<=max(c['w'],c['h'])<=3.2*s and c['area']>=.028*s*s]
 if len(big)<2:return None
 return l,cs,s,rules,big
def profile_peaks(prof,s,axis):
 sig=max(1,(.18 if axis=='x' else .14)*s);p=ndi.gaussian_filter1d(np.asarray(prof,float),sig)
 # Pad so edge maxima are also reviewed.
 q=np.pad(p,1);q[0]=q[-1]=0
 peaks,_=find_peaks(q,distance=max(3,int((.90 if axis=='x' else .70)*s)),prominence=max(1e-6,.08*float(p.max())),height=.13*float(p.max()))
 peaks=peaks-1;peaks=peaks[(peaks>=0)&(peaks<len(p))]
 return peaks,p
def cuts_for_peaks(peaks,m,prof,s,axis):
 # Between adjacent centers, minimize true foreground contact plus local
 # density, anchored loosely by midpoint, permitting nonuniform spacing.
 n=m.shape[1] if axis=='x' else m.shape[0]
 a=m.T if axis=='x' else m
 cuts=[0]
 for x,y in zip(peaks[:-1],peaks[1:]):
  center=(x+y)/2;d=y-x;L=max(int(x+1),int(center-.24*d));U=min(int(y),int(center+.24*d))
  if U<L:return None
  def cost(k):
   adj=(a[k-1]&a[k]).sum();density=a[k-1].sum()+a[k].sum()
   return float(adj*4+density*.25+.018*(k-center)**2)
  cuts.append(min(range(L,U+1),key=lambda k:(cost(k),abs(k-center),k)))
 cuts.append(n)
 return cuts
def clusters(m):
 m=np.asarray(m,bool);H,W=m.shape
 if m.size>4_000_000 or max(m.shape)>4096:return None
 z=seed_geometry(m)
 if z is None:return None
 l,cs,s,rules,big=z;bigmask=np.isin(l,[c['id'] for c in big]);nonrule=m&~np.isin(l,rules)
 xp=bigmask.sum(0)
 peaks,xprof=profile_peaks(xp,s,'x')
 if not len(peaks) or len(peaks)>64:return None
 # Main col bands can vary; no evenly spaced grid imposed.
 xcuts=cuts_for_peaks(peaks,bigmask,xprof,s,'x')
 if xcuts is None:return None
 owner=np.zeros(m.shape,np.int32);main=np.zeros_like(m);boxes=[];cells=[];row_centers=[];main_owner=np.zeros_like(owner)
 for j in range(len(peaks)-1,-1,-1):
  A,B=xcuts[j:j+2];cx=peaks[j];band=bigmask[:,A:B]
  if not band.any():continue
  yp=band.sum(1)
  ys,yprof=profile_peaks(yp,s,'y')
  if not len(ys) or len(ys)>256:return None
  yc=cuts_for_peaks(ys,band,yprof,s,'y')
  if yc is None:return None
  row_centers.append(dict(column=int(j),centers=ys.tolist(),cuts=yc))
  if len(boxes)+len(ys)>256:return None
  for i,(y,Y) in enumerate(zip(yc[:-1],yc[1:])):
   cell=nonrule[y:Y,A:B];seed=bigmask[y:Y,A:B]
   if not seed.any():continue
   b=bounding(bigmask,(A,y,B,Y))
   if b is None:continue
   x0,y0,X0,Y0=b
   # Preserve detached strokes near column center regardless of size.
   # Far-side small components are candidates for annotation, not deleted.
   support=np.zeros_like(cell)
   for c in cs:
    if c['id'] in rules or c['X']<=A or c['x']>=B or c['Y']<=y or c['y']>=Y:continue
    large=(.42*s<=max(c['w'],c['h'])<=3.2*s and c['area']>=.028*s*s)
    near=(x0-.10*s<=c['cx']<=X0+.10*s and y0-.12*s<=c['cy']<=Y0+.12*s)
    core=abs(c['cx']-cx)<=.46*s and abs(c['cy']-ys[i])<=.70*s
    if not(large or near or core):continue
    xa,xb=max(A,c['x']),min(B,c['X']);ya,yb=max(y,c['y']),min(Y,c['Y'])
    support[ya-y:yb-y,xa-A:xb-A]|=l[ya:yb,xa:xb]==c['id']
   candidate=cell&support
   yy,xx=np.nonzero(candidate)
   if not len(xx):continue
   box=(A+int(xx.min()),y+int(yy.min()),A+int(xx.max()+1),y+int(yy.max()+1))
   k=len(boxes)+1;boxes.append(box);cells.append((A,y,B,Y));main[y:Y,A:B]|=candidate
   owner[y:Y,A:B][m[y:Y,A:B]]=k;main_owner[y:Y,A:B][candidate]=k
 if len(boxes)>256:return None
 assigned=m&(owner>0);residual=m&~assigned
 assert np.array_equal(assigned|residual,m) and not np.any(assigned&residual)
 def cross(q,o):return {'x':int((q[:,:-1]&q[:,1:]&(o[:,:-1]!=o[:,1:])).sum()),'y':int((q[:-1]&q[1:]&(o[:-1]!=o[1:])).sum())}
 return dict(status='cluster_density_candidate',boxes=boxes,cells=cells,owner=owner,main_owner=main_owner,main=main,assigned=assigned,residual=residual,unclassified=m&~main,scale=s,columns=peaks.tolist(),row_centers=row_centers,contact=cross(m,owner),main_contact=cross(main,main_owner),seed_pixels=int(bigmask.sum()))


def source_cluster_review(mask,orientation='vertical'):
    """Candidate geometry only; exact source ink and unclassified parts remain."""
    from .glyph_budget import mask_evidence
    from .slanted_layout import boundary_skeleton_audit
    m=np.asarray(mask,bool)
    common=dict(used_for_recognition=False,used_for_ordered_reconstruction=False,
        coordinates='original source pixel coordinates; local cell masks use cell box origin',
        source_ink_pixels=int(m.sum()))
    if orientation!='vertical':return dict(common,status='unsupported_orientation')
    if m.size>4_000_000 or max(m.shape)>4096:return dict(common,status='review_budget')
    r=clusters(m)
    if r is None:return dict(common,status='no_confident_cluster',hypotheses=[])
    assert np.array_equal(r['main']|r['unclassified'],m) and not np.any(r['main']&r['unclassified'])
    assert np.array_equal(r['assigned']|r['residual'],m) and not np.any(r['assigned']&r['residual'])
    cells=[]
    for i,(x,y,X,Y) in enumerate(r['cells'],1):
        source=r['owner'][y:Y,x:X]==i;candidate=r['main_owner'][y:Y,x:X]==i
        assert not np.any(candidate&~source)
        cells.append(dict(cell=[x,y,X,Y],main_box=list(r['boxes'][i-1]),source_ink=mask_evidence(source),main_candidate=mask_evidence(candidate)))
    assert sum(z['source_ink']['mask_ink_pixels'] for z in cells)==int(r['assigned'].sum())
    assert sum(z['main_candidate']['mask_ink_pixels'] for z in cells)==int(r['main'].sum())
    meta={k:r[k] for k in ('status','boxes','scale','columns','row_centers','contact','main_contact','seed_pixels')}
    meta.update(cells=cells,assigned_source=mask_evidence(r['assigned']),residual_source=mask_evidence(r['residual']),
        main_candidate=mask_evidence(r['main']),unclassified_source=mask_evidence(r['unclassified']),
        source_partition_coverage=1.,main_partition_coverage=1.,
        source_boundary_skeleton=boundary_skeleton_audit(m,r['owner']),
        main_candidate_skeleton=boundary_skeleton_audit(m,r['main_owner']))
    return dict(common,status='cluster_hypothesis',hypotheses=[meta],
        warning='Review only. Main candidates may include reading annotations or exclude real strokes; unclassified ink is preserved. No automatic recognition/trajectory replacement.')
