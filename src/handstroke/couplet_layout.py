"""Unconfirmed geometry-only crop/ink ownership for tall light-paper panels."""
import numpy as np
from scipy import ndimage as ndi
from .jpstroke import otsu,bounding
from .glyph_budget import mask_evidence
def runs(v,gap=0):
 x=np.flatnonzero(v)
 return [(int(a[0]),int(a[-1])+1)for a in np.split(x,np.where(np.diff(x)>gap+1)[0]+1)if len(a)]
def layout(gray):
 g=np.asarray(gray);h,w=g.shape
 if g.ndim!=2 or g.size>1200000:raise ValueError("expected grayscale page <=1.2M pixels")
 thr=(np.percentile(g,20)+np.percentile(g,65))/2
 panels=[(x,X)for x,X in runs((g>thr).mean(0)>.40)if X-x>=.18*w]
 foreground=np.zeros_like(g,bool);main=np.zeros_like(g,bool);boxes=[]
 for x,X in panels:
  width=X-x;c=(x+X)/2
  # Local paper threshold avoids dark photographic background.
  G=g[:,x:X];threshold=otsu(G[int(.02*h):int(.98*h),int(.05*width):int(.95*width)])
  M=G<=threshold;foreground[:,x:X]=M
  # Central text column from geometric panel center; detached small
  # fragments near the side remain explicit uncertain ink, not deleted.
  lo=max(0,int(c-.34*width)-x);hi=min(width,int(c+.34*width)-x)
  L,n=ndi.label(M,np.ones((3,3)));sizes=np.bincount(L.ravel());keep=np.zeros(n+1,bool)
  for i,sl in enumerate(ndi.find_objects(L),1):
   a,b=sl;cy=(b.start+b.stop)/2
   central=lo<=cy<=hi
   edge_small=(abs(cy-width/2)>.25*width and max(a.stop-a.start,b.stop-b.start)<.18*width)
   keep[i]=central and not edge_small and sizes[i]>=3
  Q=keep[L];# retain the whole selected components, not clipped by center band
  main[:,x:X]=Q
  row=np.count_nonzero(Q,axis=1)>=1
  for a,b in runs(row,gap=max(2,round(.045*width))):
   if b-a<.08*width:continue
   box=bounding(Q,(0,a,width,b))
   if box:boxes.append((x,[x+box[0],box[1],x+box[2],box[3]]))
 other=foreground&~main
 assert np.array_equal(main|other,foreground)and not (main&other).any()
 return dict(status="panel_layout_review",panels=panels,boxes=[b for _,b in sorted(boxes,key=lambda z:(-z[0],z[1][1]))],foreground=foreground,main=main,other_or_uncertain=other)
