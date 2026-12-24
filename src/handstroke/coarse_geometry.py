"""Optional coarse index for label-blind long-line and relative shape features."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .spatial_geometry import coalesce
VERSION=1
AXIS_GRID=5
AXIS_BINS=8
REL_GRID=7
REL_BINS=4
AXIS_SIZE=AXIS_GRID*AXIS_GRID*AXIS_BINS
REL_SIZE=REL_GRID*REL_GRID*REL_BINS+4*4
def unit(x):return (x/max(float(np.linalg.norm(x)),1e-12)).astype(np.float32)
def features(v):
    v=coalesce(v);p=v[:,:2];u=v[:,2:4];c=p+.5*u;L=np.linalg.norm(u,axis=1);w=np.maximum(L,.035)
    n=np.maximum(1,np.ceil(L*12).astype(int));ids=np.repeat(np.arange(len(v)),n);off=np.repeat(np.cumsum(n)-n,n)
    t=(np.arange(len(ids))-off+.5)/n[ids];q=p[ids]+t[:,None]*u[ids]
    x=np.clip(q[:,0]*(AXIS_GRID-1),0,AXIS_GRID-1);y=np.clip(q[:,1]*(AXIS_GRID-1),0,AXIS_GRID-1)
    theta=(np.arctan2(u[:,1],u[:,0])%np.pi)*AXIS_BINS/np.pi;tw=theta[ids];k0=np.floor(tw).astype(int)%AXIS_BINS;kt=tw%1
    xp=np.floor(x).astype(int);yp=np.floor(y).astype(int);fx=x%1;fy=y%1
    mass=w[ids]**2/n[ids];hist=np.zeros(AXIS_SIZE);rel=np.clip((L[ids]-.035)/.035,0,1)
    for X,Y,sw in ((xp,yp,(1-fx)*(1-fy)),(xp+1,yp,fx*(1-fy)),(xp,yp+1,(1-fx)*fy),(xp+1,yp+1,fx*fy)):
        loc=(np.clip(Y,0,AXIS_GRID-1)*AXIS_GRID+np.clip(X,0,AXIS_GRID-1))*AXIS_BINS
        hist+=np.bincount(loc+k0,weights=mass*sw*rel*(1-kt),minlength=AXIS_SIZE)
        hist+=np.bincount(loc+(k0+1)%AXIS_BINS,weights=mass*sw*rel*kt,minlength=AXIS_SIZE)
        for k in range(AXIS_BINS):hist+=np.bincount(loc+k,weights=mass*sw*(1-rel)/AXIS_BINS,minlength=AXIS_SIZE)
    hist=ndi.gaussian_filter(hist.reshape(AXIS_GRID,AXIS_GRID,AXIS_BINS),(.65,.65,.65),mode=('constant','constant','wrap')).ravel()
    H=np.zeros((REL_GRID,REL_GRID,REL_BINS),float);R=np.zeros((4,4),float);ii,jj=np.triu_indices(len(v),1)
    if len(ii):
        d=c[ii]-c[jj];weight=w[ii]*w[jj];a=u/np.maximum(L[:,None],1e-12)
        cos=np.abs(np.sum(a[ii]*a[jj],axis=1));ang=np.arccos(np.clip(cos,0,1))*(REL_BINS-1)/(np.pi/2)
        reliable=(L[ii]>=.035)&(L[jj]>=.035);ang=np.where(reliable,ang,(REL_BINS-1)/2);ab=np.rint(ang).astype(int)
        for D in (d,-d):
            X=np.clip((D[:,0]+1)*.5*(REL_GRID-1),0,REL_GRID-1);Y=np.clip((D[:,1]+1)*.5*(REL_GRID-1),0,REL_GRID-1)
            x0=np.floor(X).astype(int);y0=np.floor(Y).astype(int);fx=X%1;fy=Y%1
            for x,y,sw in ((x0,y0,(1-fx)*(1-fy)),(x0+1,y0,fx*(1-fy)),(x0,y0+1,(1-fx)*fy),(x0+1,y0+1,fx*fy)):
                np.add.at(H,(np.clip(y,0,REL_GRID-1),np.clip(x,0,REL_GRID-1),ab),.5*weight*sw)
        ratio=np.abs(np.log(w[ii]/w[jj]));rr=np.clip(np.rint(ratio*1.5).astype(int),0,3);np.add.at(R,(ab,rr),weight)
        H=ndi.gaussian_filter(H,(.65,.65,.55),mode='constant');R=ndi.gaussian_filter(R,.55,mode='constant')
    return unit(hist),unit(np.r_[unit(H.ravel()),.5*unit(R.ravel())])
class GeometryIndex:
    def __init__(self,index,cache):
        self.index=index;cache=Path(cache)if cache else None
        if cache and cache.exists():
            with np.load(cache,allow_pickle=False)as z:
                if int(z['version'])==VERSION and str(z['sha'])==index.archive_sha and z['axis'].shape==(len(index.chars)*2,AXIS_SIZE) and z['relation'].shape==(len(index.chars)*2,REL_SIZE):
                    self.axis=z['axis'];self.relation=z['relation'];return
        A=[];R=[]
        for i in range(len(index.chars)):
            for j in (0,1):
                a,r=features(index.get(i,j));A.append(a);R.append(r)
        self.axis=np.stack(A);self.relation=np.stack(R)
        if cache:
            temp=cache.with_suffix('.tmp.npz');np.savez_compressed(temp,axis=self.axis,relation=self.relation,version=VERSION,sha=index.archive_sha);temp.replace(cache)
    def components(self,vlist):
        f=[features(v)for v in vlist];a=np.stack([x[0]for x in f]);r=np.stack([x[1]for x in f])
        return (a@self.axis.T).reshape(len(vlist),-1,2),(r@self.relation.T).reshape(len(vlist),-1,2)
    def blend(self,vlist,old):
        A,R=self.components(vlist);return .60*old+.25*A+.15*R
def diverse_candidates(old,axis,relation,n):
    n=min(n,len(old));order=np.argsort(-old,kind='stable');used=set();out=[]
    def add(indices,quota):
        count=0
        for i in indices:
            if int(i) in used:continue
            if len(out)>=n or count>=quota:break
            used.add(int(i));out.append(int(i));count+=1
    add(order,n//2);add(np.argsort(-axis,kind='stable'),n//4);add(np.argsort(-relation,kind='stable'),n//8)
    add(np.argsort(-(.6*old+.25*axis+.15*relation),kind='stable'),n//8);add(order,n)
    return np.asarray(out,np.int64)
