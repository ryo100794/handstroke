"""Explicit historical image reference comparison, never used to infer stroke order."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .jpstroke import thin
SZ=40
VERSIONS=('raster','geometry','hybrid')
def normalized_roi(mask,affine=False):
    m=np.asarray(mask,bool);ys,xs=np.nonzero(m)
    if len(xs)<3:return None
    q=m[ys.min():ys.max()+1,xs.min():xs.max()+1];h,w=q.shape
    if affine and .35<=w/max(1,h)<=2.85:W=H=SZ-4
    else:
        s=(SZ-4)/max(h,w);W=max(1,round(w*s));H=max(1,round(h*s))
    c=np.asarray(Image.fromarray(q.astype(np.uint8)*255).resize((W,H),Image.Resampling.BILINEAR))>=64
    v=np.zeros((SZ,SZ),bool);y=(SZ-H)//2;x=(SZ-W)//2;v[y:y+H,x:x+W]=c
    if v.sum()<3:return None
    return v,float(np.log((w+1)/(h+1)))
def direction_histogram(sk):
    # Axis orientation invariant to drawing direction. Local principal axis
    # over 7x7 support; coherent long runs contribute at many points and
    # receive greater weight than tiny or isotropic junctions.
    s=sk.astype(np.float32);Y,X=np.mgrid[-3:4,-3:4].astype(np.float32);one=np.ones((7,7),np.float32)
    n=ndi.correlate(s,one);den=np.maximum(1,n)
    mx=ndi.correlate(s,X)/den;my=ndi.correlate(s,Y)/den
    xx=ndi.correlate(s,X*X)/den-mx*mx;yy=ndi.correlate(s,Y*Y)/den-my*my;xy=ndi.correlate(s,X*Y)/den-mx*my
    spread=np.sqrt(np.maximum(0,(xx-yy)**2+4*xy**2));trace=np.maximum(xx+yy,1e-6)
    angle=(.5*np.arctan2(2*xy,xx-yy))%np.pi;coherence=spread/trace
    weight=np.sqrt(np.maximum(0,trace))*coherence*sk
    sy,sx=np.nonzero(sk);a=angle[sy,sx]*8/np.pi;lo=np.floor(a).astype(int)%8;frac=a-np.floor(a)
    hist=np.zeros((4,4,8),np.float32);cy=np.minimum(3,sy*4//SZ);cx=np.minimum(3,sx*4//SZ)
    np.add.at(hist,(cy,cx,lo),weight[sy,sx]*(1-frac));np.add.at(hist,(cy,cx,(lo+1)%8),weight[sy,sx]*frac)
    hist=ndi.gaussian_filter(hist,(.35,.35,0),mode='constant');hist/=max(float(hist.sum()),1e-8)
    return hist.ravel()
def describe(mask):
    d=normalized_roi(mask,False);e=normalized_roi(mask,True)
    if d is None or e is None:return None
    feat={}
    for k,(m,aspect) in [('iso',d),('aff',e)]:
        sk=thin(m);s=sk.astype(np.float32);n=float(s.sum())
        if n<1:return None
        feat[k+'_sk']=s.ravel()/n;feat[k+'_dt']=np.minimum(ndi.distance_transform_edt(~sk),12).astype(np.float32).ravel()/SZ
        # Spatial foreground overlap and local tangent relationship.
        r=ndi.gaussian_filter(m.astype(np.float32),.75);r/=max(np.linalg.norm(r),1e-8)
        feat[k+'_ink']=r.ravel();feat[k+'_dir']=direction_histogram(sk)
    feat['aspect']=d[1];return feat
class HistoricalReference:
    """Reference labels are metadata, not used to generate observed strokes."""
    def __init__(self,features,labels,ids):
        if not features or any(v is None for v in features) or len(features)!=len(labels) or len(ids)!=len(labels):raise ValueError('invalid reference bank')
        if len(labels)>5000:raise ValueError('reference bank limit 5000')
        if len(set(ids))!=len(ids):raise ValueError('duplicate reference id')
        if any(len(str(c))!=1 for c in labels):raise ValueError('reference labels must be single Unicode characters')
        self.labels=np.asarray(labels);self.ids=np.asarray(ids);self.data={k:np.asarray([v[k]for v in features],np.float32) for k in features[0]}
    @classmethod
    def from_npz(cls,path):
        import zipfile
        with zipfile.ZipFile(path) as archive:
            if sum(x.file_size for x in archive.infolist())>220_000_000 or len(archive.infolist())>12:
                raise ValueError('reference bank expanded-size limit')
        with np.load(path,allow_pickle=False) as z:
            labels=z['labels'];ids=z['ids'];keys=('iso_sk','iso_dt','iso_ink','iso_dir','aff_sk','aff_dt','aff_ink','aff_dir','aspect')
            n=len(labels)
            if n<1 or n>5000 or len(ids)!=n:raise ValueError('bad reference bank length')
            d={k:z[k]for k in keys}
            for k,v in d.items():
                w=128 if k.endswith('dir')else SZ*SZ
                if v.shape!=((n,)if k=='aspect'else(n,w)) or not np.all(np.isfinite(v)):raise ValueError('invalid feature '+k)
            return cls([{k:v[i]for k,v in d.items()}for i in range(n)],labels,ids)
    def save(self,path):
        np.savez_compressed(path,labels=self.labels,ids=self.ids,**self.data)
    def query(self,mask,mode='hybrid',k=5,exclude_prefix=None):
        if mode not in VERSIONS:raise ValueError('bad mode')
        q=describe(mask)
        if q is None:return []
        dist=[];ds=[]
        for key in ('iso','aff'):
            ch=.5*(self.data[key+'_dt']@q[key+'_sk']+self.data[key+'_sk']@q[key+'_dt'])
            ras=np.clip(1-self.data[key+'_ink']@q[key+'_ink'],0,2)
            dr=.5*np.abs(self.data[key+'_dir']-q[key+'_dir']).sum(1)
            ar=np.minimum(np.abs(self.data['aspect']-q['aspect']),2)/2
            if mode=='raster':score=ras+.08*ar
            elif mode=='geometry':score=4*ch+.45*dr+.07*ar
            else:score=.40*ras+2.4*ch+.24*dr+.06*ar
            dist.append(score);ds.append((ras,ch,dr,ar))
        # Normalize isotropic/affine separately; mild affine penalty keeps
        # aspect informative and avoids wholesale shape warping.
        choose=dist[1]+.035<dist[0];score=np.minimum(dist[0],dist[1]+.035)
        idx=np.argsort(score,kind='stable');seen=set();out=[]
        for i in idx:
            if exclude_prefix and str(self.ids[i]).startswith(exclude_prefix):continue
            ch=str(self.labels[i]);
            if ch in seen:continue
            seen.add(ch);j=int(choose[i]);vals=ds[j]
            out.append(dict(char=ch,distance=float(score[i]),reference_id=str(self.ids[i]),normalization='affine'if j else'isotropic',raster=float(vals[0][i]),skeleton_chamfer=float(vals[1][i]),axis_position=float(vals[2][i]),aspect=float(vals[3][i])))
            if len(out)>=k:break
        return out

def build_manifest(manifest,output):
    """Manifest records contain image, box [x,y,X,Y], label and reference_id."""
    from .jpstroke import read_mask
    p=Path(manifest);doc=json.loads(p.read_text());records=doc['records']
    if not 1<=len(records)<=5000:raise ValueError('reference manifest record limit 5000')
    f=[];labels=[];ids=[];skipped=[];cache={}
    for r in records:
        path=Path(r['image']);path=path if path.is_absolute() else p.parent/path
        if path not in cache:cache={path:read_mask(path,polarity=doc.get('polarity','dark-ink'))[1]}
        m=cache[path];x,y,X,Y=map(int,r['box'])
        if not 0<=x<X<=m.shape[1] or not 0<=y<Y<=m.shape[0]:raise ValueError('invalid reference box')
        z=describe(m[y:Y,x:X])
        if z is None:skipped.append(r['reference_id']);continue
        f.append(z);labels.append(r['label']);ids.append(r['reference_id'])
    bank=HistoricalReference(f,labels,ids);bank.save(output)
    return dict(reference_count=len(labels),label_count=len(set(labels)),skipped=skipped,manifest_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args();print(json.dumps(build_manifest(a.manifest,a.output),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
