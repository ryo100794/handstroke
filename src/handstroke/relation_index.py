"""Order-free line-support and spatial-relation retrieval review.

Multi-instance vector coverage allows fragments of a long line to match
several observed supports. Pair displacement, absolute/relative axis, soft
connections and isolated short marks add independent geometric evidence.
No source trajectories or dictionary stroke sequence are changed.
"""
import numpy as np
from scipy import ndimage as ndi
from .glyph_budget import WorkBudget,GlyphReview,mask_evidence
from .vector_match import image_vectors

def norm(a):
    return a/max(float(np.linalg.norm(a)),1e-10)
def cross(u,v):return u[...,0]*v[...,1]-u[...,1]*v[...,0]
def geometry(v):
    v=np.asarray(v,float);a=v[:,:2];u=v[:,2:4];b=a+u;c=(a+b)/2;L=np.linalg.norm(u,axis=1);axis=u/np.maximum(L[:,None],1e-10);arc=np.maximum(v[:,4],L);mass=np.maximum(arc,.03)
    # This is a soft geometric relation, not observed pen order.
    def endpoint_dist(p):
        d=p[:,None,:]-a[None,:,:];t=np.clip(np.sum(d*u[None,:,:],2)/np.maximum(L[None,:]**2,1e-10),0,1)
        return np.linalg.norm(d-t[...,None]*u[None,:,:],axis=2)
    gap=np.minimum(endpoint_dist(a),endpoint_dist(b));gap=np.minimum(gap,gap.T)
    den=cross(u[:,None,:],u[None,:,:]);shift=a[None,:,:]-a[:,None,:];safe=np.where(abs(den)>1e-10,den,1.)
    t=cross(shift,u[None,:,:])/safe;s=cross(shift,u[:,None,:])/safe
    hit=(abs(den)>1e-10)&(t>=0)&(t<=1)&(s>=0)&(s<=1)
    gap=np.where(hit,0.,gap);np.fill_diagonal(gap,10.)
    axial=np.abs(cross(axis[:,None,:],axis[None,:,:]))
    interior=hit*np.clip(np.minimum(np.minimum(t,1-t),np.minimum(s,1-s))/.10,0,1)
    contact=np.exp(-gap/.045)*axial;np.fill_diagonal(contact,0)
    # Keep disconnected short marks separately; direction uncertain for dots.
    isolation=np.clip((gap.min(1)-.02)/.07,0,1);short=np.clip((.18-arc)/.12,0,1)*isolation
    # Use intersection point when supported, not the midpoint of long vectors.
    ji=a[:,None,:]+np.clip(t,0,1)[...,None]*u[:,None,:]
    jj=a[None,:,:]+np.clip(s,0,1)[...,None]*u[None,:,:]
    fallback=(c[:,None,:]+c[None,:,:])/2
    junction=np.where(hit[...,None],(ji+jj)/2,fallback)
    return dict(a=a,b=b,c=c,u=u,L=L,axis=axis,arc=arc,mass=mass,gap=gap,contact=contact,crossing=interior*axial,short=short,junction=junction)

def hist2d(p,w,n):
    x=np.clip(p[:,0]*(n-1),0,n-1);y=np.clip(p[:,1]*(n-1),0,n-1);ix=np.clip(np.rint(x).astype(int),0,n-1);iy=np.clip(np.rint(y).astype(int),0,n-1)
    h=np.bincount(iy*n+ix,weights=w,minlength=n*n).reshape(n,n)
    return ndi.gaussian_filter(h,.65).ravel()

def signature(g):
    c=g['c'];L=g['L'];ax=g['axis'];arc=g['arc'];M=g['mass'];n=len(c)
    # Absolute long support is drawn at multiple points rather than just a
    # centroid. Pair hist encodes relative slot and axial relation explicitly.
    axis=np.arctan2(ax[:,1],ax[:,0])%np.pi;r=np.round(axis/np.pi*8).astype(int)%8
    p=(g['a'][:,None,:]+np.linspace(.1,.9,5)[None,:,None]*g['u'][:,None,:]).reshape(-1,2)
    x=np.clip(np.round(p[:,0]*5).astype(int),0,5);y=np.clip(np.round(p[:,1]*5).astype(int),0,5)
    h=np.bincount(((y*6+x)*8)+np.repeat(r,5),weights=np.repeat(np.maximum(L,.01)**1.15,5),minlength=6*6*8).reshape(6,6,8)
    h=ndi.gaussian_filter(h,(.65,.65,.55),mode=('constant','constant','wrap')).ravel()
    # Directed pair histogram keeps relative left/right & up/down; axial
    # directions are pi-periodic. Pair weight has a small mass floor.
    i,j=np.where(~np.eye(n,dtype=bool));d=c[j]-c[i]
    dx=np.clip(np.rint((d[:,0]+1)*3).astype(int),0,6);dy=np.clip(np.rint((d[:,1]+1)*3).astype(int),0,6)
    rr=np.clip(np.rint(abs(np.sin(axis[i]-axis[j]))*3).astype(int),0,3)
    # Include the first axis and pair relation to retain parallel line offsets.
    pidx=(((dy*7+dx)*4+rr)*8+r[i])
    pp=np.bincount(pidx,weights=np.sqrt(M[i]*M[j])*np.sqrt(np.maximum(L[i],.025)*np.maximum(L[j],.025)),minlength=7*7*4*8).reshape(7,7,4,8)
    pp=ndi.gaussian_filter(pp,(.65,.65,.55,.5),mode=('constant','constant','nearest','wrap')).ravel()
    # Junction/crossing spatial map: approximate geometric intersection and
    # nearby endpoint relations represented separately from mere raster occupancy.
    ii,jj=np.triu_indices(n,1);pair=g['junction'][ii,jj]
    T=np.r_[hist2d(pair,g['contact'][ii,jj],6),hist2d(pair,g['crossing'][ii,jj],6)]
    dots=hist2d(c,g['short']+np.maximum(0,.045-L)*.35,6)
    # A short isolated mark does not vanish even if its length is near zero.
    return norm(np.r_[np.sqrt(.42)*norm(h),np.sqrt(.36)*norm(pp),np.sqrt(.14)*norm(T),np.sqrt(.08)*norm(dots)]).astype(np.float32)

def directed(A,B):
    a=A['a'];u=A['u'];c=B['a'];v=B['u'];L=B['L']
    P=(a[:,None,:]+np.array([.08,.30,.50,.70,.92])[None,:,None]*u[:,None,:]).reshape(-1,2)
    d=P[:,None,:]-c[None,:,:];t=np.clip(np.sum(d*v[None,:,:],axis=2)/np.maximum(L[None,:]**2,1e-10),0,1)
    dist=np.linalg.norm(d-t[...,None]*v[None,:,:],axis=2)
    # Short-point orientation is uncertain; long-line angular error scales
    # as shared physical length times sine of the axial mismatch.
    orient=np.abs(cross(np.repeat(A['axis'],5,axis=0)[:,None,:],B['axis'][None,:,:]))
    common=np.minimum(np.repeat(A['L'],5)[:,None],B['L'][None,:])
    angle=common*orient*np.clip((common-.035)/.05,0,1)
    cost=.76*np.minimum(dist/.18,1.)+.24*np.minimum(angle/.18,1.)
    # Each sample can use a different opposing vector, handling fragments
    # and long collinear supports. No joining or trajectory output.
    mn=cost.min(1).reshape(len(A['a']),5).mean(1);weights=A['mass']/A['mass'].sum()
    # Isolated short marks face a positional penalty even if mass is small.
    isolated=float(np.max(A['short']*np.minimum(dist.min(1).reshape(len(A['a']),5).mean(1)/.12,1.)))
    return float(mn@weights),isolated

def complexity(g):
    return np.array([g['arc'].sum(),g['contact'].sum()/2,g['crossing'].sum()/2],dtype=float)
def complexity_penalty(a,b):
    # Total geometric support is independent of segment count; tolerance
    # handles jagged thinned curves, broken ink and segmentation granularity.
    A=np.asarray(a,float);B=np.asarray(b,float)
    mass=np.clip((abs(np.log((A[...,0]+.2)/(B[...,0]+.2)))-.18)/.80,0,1)
    junction=np.mean(np.clip((abs(np.log((A[...,1:]+.5)/(B[...,1:]+.5)))-.25)/1.4,0,1),axis=-1)
    return mass,junction
def compare(a,b,sa,sb):
    missing,iso1=directed(a,b);extra,iso2=directed(b,a)
    # Pair signatures encode the relative positions of connected/parallel and
    # crossing supports. No one-to-one requirement for fragmented lines.
    # These are normalized geometric scores, not calibrated probabilities.
    local=.5*(missing+extra);relation=max(0,1-float(sa@sb));isolated=.5*(iso1+iso2)
    return dict(total=.62*local+.28*relation+.10*isolated,missing=missing,extra=extra,relation=relation,isolated=isolated)

class RelationIndex:
    def __init__(self,index):
        self.idx=index;self.geometry=[];F=[];C=[]
        for i,c in enumerate(index.chars):
            pair=[geometry(index.get(i,j))for j in (0,1)];F.append([signature(v)for v in pair]);C.append([complexity(v)for v in pair])
            # Retain only linear-size fields for fine support scoring.
            self.geometry.append([{k:z.astype(np.float32) for k,z in v.items() if k not in ('gap','contact','crossing','junction')} for v in pair])
        self.F=np.asarray(F,dtype=np.float32);self.C=np.asarray(C,dtype=np.float32)
    def query(self,mask,old,k=100,shortlist=80,structured=False):
        work=WorkBudget();work.preflight(mask);work.check('relation','shortlist',shortlist)
        if old.get('status')=='review_budget':
            d=old['review'];raise GlyphReview(d['stage'],d['reason'],d['observed'],d['limit'],d.get('graph_stats'),d.get('work_counters'))
        # Use existing candidate hypotheses without selecting a ground-truth
        # character. The original observed graph remains in legacy result.
        hs=sorted(old.get('hypotheses',[]),key=lambda z:(z['geometry_cost'],z['id']))
        chosen=[image_vectors(mask)]
        for h in hs:
            q=np.array(h['vectors'])
            if not len(q)or any(np.array_equal(q,x) for x in chosen):continue
            chosen.append(q)
            if len(chosen)>=3:break
        for x in chosen:work.check('relation','geometry_vectors',len(x))
        G=[geometry(v)for v in chosen];Q=np.asarray([signature(x)for x in G])
        sims=np.einsum('cvf,qf->cvq',self.F,Q,optimize=True)
        QC=np.asarray([complexity(g)for g in G]);mp,jp=complexity_penalty(QC[None,None,:,:],self.C[:,:,None,:])
        if structured:sims=sims-.18*mp-.06*jp
        sims=sims.max((1,2))
        ranked=np.argsort(-sims,kind='stable')
        coarse=ranked[:shortlist]
        old_ids=[self.idx.lookup[z['char']]for z in old.get('candidates',[]) if z['char']in self.idx.lookup]
        union=sorted(set(coarse.tolist()+old_ids))
        result=[]
        for i in union:
            best=None
            for qi,g in enumerate(G):
                for j,t in enumerate(self.geometry[i]):
                    work.tick('relation_rerank','geometry_pair_cells',len(g['a'])*len(t['a'])*10)
                    s=compare(g,t,Q[qi],self.F[i,j])
                    if structured:
                        mass=float(mp[i,j,qi]);junction=float(jp[i,j,qi])
                        s=dict(s,mass_penalty=mass,junction_penalty=junction,total=.80*s['total']+.14*mass+.06*junction)
                    if best is None or s['total']<best['total']:best=dict(s,query_variant=qi,reference_variant=j)
            result.append(dict(char=self.idx.chars[i],**best))
        result.sort(key=lambda z:(z['total'],z['char']))
        # Preserve the actual coarse stage ranking of all labels for diagnostic.
        return result[:k],[self.idx.chars[i]for i in coarse],len(union),work.counters

def main():
    import argparse,json,time
    from pathlib import Path
    from .jpstroke import read_mask,bounding
    from .vector_match import Index
    from .combined_compare import CombinedIndex
    from .retrace_hypotheses import RetraceIndex
    from .segmentation import VectorScoreAdapter
    from .stroke import fuse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image');p.add_argument('output',type=Path);p.add_argument('--index-dir',type=Path,required=True);p.add_argument('--structured',action='store_true');a=p.parse_args()
    _,raw,_=read_mask(a.image,polarity='dark-ink',min_area=1);_,m,_=read_mask(a.image,polarity='dark-ink');box=bounding(m,(0,0,m.shape[1],m.shape[0]))
    if box is None:raise ValueError('empty source')
    x,y,X,Y=box;z=m[y:Y,x:X];I=a.index_dir;idx=Index.build(I/'kanjivg.zip',I/'vector_index.npz');old=VectorScoreAdapter(RetraceIndex(CombinedIndex(idx,I/'aspect_features.npz'))).query(z)
    start=time.monotonic();R=RelationIndex(idx);build=time.monotonic()-start
    try:
        ranked,coarse,union,counters=R.query(z,old,structured=a.structured);status='review'
    except GlyphReview as e:
        ranked=[];coarse=[];union=0;counters=e.details;status='review_budget'
    out=dict(status=status,recognition_confirmed=False,source=mask_evidence(raw),working=mask_evidence(m),uncertain=mask_evidence(raw&~m),box=box,legacy=old.get('candidates',[])[:10],relation=ranked[:10],fused=fuse(old.get('candidates',[]),ranked,weight=.35,k=10),coarse_candidates=coarse,union=union,work_counters=counters,build_seconds=build,structured=a.structured,source_graph_modified=False,ordered_reconstruction_modified=False)
    a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
