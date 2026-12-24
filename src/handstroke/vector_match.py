#!/usr/bin/env python3
"""JPStroke 0.2. Order-independent position/vector retrieval.
KanjiVG copyright Ulrich Apel and contributors, CC BY-SA 3.0.
Derived vector data retains CC BY-SA 3.0. No handwriting labels in search.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw
from .jpstroke import load_templates, sha256, thin, graph, resample, LICENSE, read_mask, segment

VERSION=3
ANGLE=60.
GRID=8
BINS=8
# A common square with top-left origin; no translation/rotation/reflection invariance
# beyond translation and scale. Preserve vertical/horizontal aspect ratio.
def normalize(paths):
    pts=np.vstack(paths); lo=pts.min(0); span=np.maximum(pts.max(0)-lo,1e-9)
    scale=max(span.max(),1.)
    return [(p-lo)/scale for p in paths],lo,scale

def split_turns(p, angle=ANGLE):
    """Arc-length smoothing and multiscale tangent comparison, split recursively.
    Input normalized to long side 1; minimum useful arc length ~0.035.
    Return original-geometry subpaths (overlap at split vertex only)."""
    p=resample(np.asarray(p,float),.0125)
    if len(p)<5: return [p]
    smooth=ndi.gaussian_filter1d(p,1.,axis=0,mode='nearest')
    smooth[[0,-1]]=p[[0,-1]]
    def recur(a,b):
        if b-a<7:return [p[a:b+1]]
        scores=np.zeros(b-a+1)
        # compare tangents at local and broad windows, reject digitization wiggles
        for w in (3,5,8):
            ii=np.arange(a+w,b-w+1)
            if not len(ii):continue
            u=smooth[ii]-smooth[ii-w];v=smooth[ii+w]-smooth[ii]
            ns=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
            cos=np.sum(u*v,axis=1)/np.maximum(ns,1e-10)
            val=np.degrees(np.arccos(np.clip(cos,-1,1)))
            val=np.where(ns>=.00055,val,0.)
            scores[ii-a]=np.maximum(scores[ii-a],val)
        # broad cumulative turns: if a long curved line changes heading by ≥60°, split
        j=int(scores.argmax())+a
        if scores[j-a]+1e-8>=angle:
            return recur(a,j)+recur(j,b)
        # Smooth gradual turn: compare the initial tangent with all later
        # tangents. A half-circle is split even with no sharp local corner.
        ii=np.arange(a+3,b-2)
        if len(ii)<2:return [p[a:b+1]]
        tangent=smooth[ii+2]-smooth[ii-2]
        norms=np.linalg.norm(tangent,axis=1)
        base=tangent[0]
        co=(tangent@base)/np.maximum(norms*norms[0],1e-10)
        degrees=np.degrees(np.arccos(np.clip(co,-1,1)))
        crossings=np.flatnonzero((degrees>=angle-1e-7)&(norms>.025))
        if len(crossings):
            j=int(np.clip(ii[crossings[0]],a+3,b-3))
            return recur(a,j)+recur(j,b)
        return [p[a:b+1]]
    return recur(0,len(p)-1)

def orient(q):
    a,b=q[0],q[-1]
    # choose endpoint closest to origin (top left); lexicographic tie break
    ka=(float(a@a),float(a[1]),float(a[0]));kb=(float(b@b),float(b[1]),float(b[0]))
    return q if ka<=kb else q[::-1].copy()

def vectors(paths):
    p,lo,s=normalize(paths)
    out=[]
    for i,path in enumerate(p):
        for q in split_turns(path):
            q=orient(q)
            a,b=q[0],q[-1]; L=np.linalg.norm(np.diff(q,axis=0),axis=1).sum()
            # very small path is a point feature; do not silently delete small dots
            out.append([*a,*(b-a),float(L),i])
    return np.asarray(sorted(out,key=lambda r:(r[0]**2+r[1]**2,r[1],r[0],r[2],r[3])),np.float32).reshape(-1,6)

def chains(mask):
    """Break skeleton at junctions, then pair collinear continuations.
    Junctions can create branches unlike recorded pen paths; merge only if
    outgoing tangents turn <60 degrees. Every graph edge visited once."""
    p,r,c,_,degree=graph(mask);adj=[[] for _ in p]
    for a,b in zip(r,c):adj[a].append(int(b))
    used=set(); out=[]
    def trace(a,b):
        ids=[a,b]; used.add(tuple(sorted((a,b))))
        while len(adj[b])==2:
            nxt=next(x for x in adj[b] if x!=a)
            e=tuple(sorted((b,nxt)))
            if e in used:break
            ids.append(nxt);used.add(e);a,b=b,nxt
        return ids
    for a in range(len(p)):
        if degree[a]==0:out.append([a])
        elif degree[a]!=2:
            for b in adj[a]:
                if tuple(sorted((a,b))) not in used:out.append(trace(a,b))
    for a in range(len(p)):
        for b in adj[a]:
            if tuple(sorted((a,b))) not in used:out.append(trace(a,b))
    # Combine opposite branches at the same graph vertex. Greedy strongest pair.
    # Work in skeleton pixels, fit tangent over up to 5 points.
    while True:
        endpoints={}
        for i,q in enumerate(out):
            if len(q)<2 or q[0]==q[-1]:continue
            for k in (0,1):
                a=q if k==0 else q[::-1]
                endpoints.setdefault(a[0],[]).append((i,k,p[a[min(5,len(a)-1)]]-p[a[0]]))
        best=None
        for node,items in endpoints.items():
            for k,(i,ei,vi) in enumerate(items):
                for j,ej,vj in items[k+1:]:
                    if i==j:continue
                    co=float(vi@vj)/(max(np.linalg.norm(vi)*np.linalg.norm(vj),1e-9))
                    if co<-.5 and (best is None or co<best[0]):best=(co,i,ei,j,ej)
        if best is None:break
        _,i,ei,j,ej=best
        a=out[i] if ei==1 else out[i][::-1]
        b=out[j] if ej==0 else out[j][::-1]
        out[i]=a+b[1:];out.pop(j)
    paths=[p[q] for q in out]
    if not paths:raise ValueError('empty skeleton')
    # Suppress short spurs at junctions only, not isolated dots.
    span=max(np.ptp(p,axis=0).max(),1.)
    keep=[]
    for q,pth in zip(out,paths):
        length=np.linalg.norm(np.diff(pth,axis=0),axis=1).sum()
        isspur=len(q)>1 and ((degree[q[0]]==1 and degree[q[-1]]>2) or (degree[q[-1]]==1 and degree[q[0]]>2))
        if not(isspur and length<.025*span):keep.append(pth)
    return keep or paths

def image_vectors(mask):return vectors(chains(thin(np.pad(mask,2))))

def template_graph(paths):
    pp,_,_=normalize(paths)
    im=Image.new('L',(104,104));d=ImageDraw.Draw(im)
    for p in pp:
        a=[tuple(x) for x in np.rint(3+p*97).astype(int)]
        if len(a)>1:d.line(a,fill=255,width=1)
        else:d.point(a[0],fill=255)
    return image_vectors(np.asarray(im)>0)

def embedding(v):
    # Soft spatial-direction histogram with length-weighted line samples.
    # Axial direction avoids sign flips when near-equal distance to top-left.
    h=np.zeros(GRID*GRID*BINS,np.float32)
    lengths=np.maximum(v[:,4],np.linalg.norm(v[:,2:4],axis=1))
    ns=np.maximum(1,np.ceil(lengths*GRID*2).astype(int))
    ids=np.repeat(np.arange(len(v)),ns)
    offsets=np.repeat(np.cumsum(ns)-ns,ns)
    t=(np.arange(len(ids))-offsets+.5)/ns[ids]
    q=v[ids];xx=np.clip((q[:,0]+t*q[:,2])*(GRID-1),0,GRID-1);yy=np.clip((q[:,1]+t*q[:,3])*(GRID-1),0,GRID-1)
    a=(np.arctan2(q[:,3],q[:,2])%np.pi)/np.pi*BINS
    a0=np.floor(a).astype(int)%BINS;f=a%1;w=np.maximum(q[:,4],.035)/ns[ids]
    x0=np.floor(xx).astype(int);y0=np.floor(yy).astype(int);fx=xx%1;fy=yy%1
    for xi,yi,weight in [(x0,y0,(1-fx)*(1-fy)),(x0+1,y0,fx*(1-fy)),(x0,y0+1,(1-fx)*fy),(x0+1,y0+1,fx*fy)]:
        loc=(np.clip(yi,0,GRID-1)*GRID+np.clip(xi,0,GRID-1))*BINS
        h+=np.bincount(loc+a0,weights=weight*w*(1-f),minlength=h.size)
        h+=np.bincount(loc+(a0+1)%BINS,weights=weight*w*f,minlength=h.size)
    h=h.reshape(GRID,GRID,BINS)
    h=ndi.gaussian_filter(h,(.75,.75,.65),mode=('constant','constant','wrap'))
    occupancy=h.sum(2)
    # Direction sensitive + spatial marginals, exact dense cosine search
    z=np.concatenate([h.ravel()/max(np.linalg.norm(h),1e-9),.65*occupancy.ravel()/max(np.linalg.norm(occupancy),1e-9)])
    return (z/max(np.linalg.norm(z),1e-9)).astype(np.float32)

def assignment(a,b):
    """Minimum-cost matching of variable-size vector sets with dummy deletions."""
    p=a[:,:2];q=b[:,:2];u=a[:,2:4];v=b[:,2:4]
    la=np.maximum(a[:,4],.035);lb=np.maximum(b[:,4],.035)
    # Endpoint ordering is nominal; compare reversed too to handle ties.
    da=np.linalg.norm(p[:,None]-q[None],axis=2)+np.linalg.norm((p+u)[:,None]-(q+v)[None],axis=2)
    db=np.linalg.norm(p[:,None]-(q+v)[None],axis=2)+np.linalg.norm((p+u)[:,None]-q[None],axis=2)
    pos=np.minimum(da,db)*.5
    dot=np.abs(u@v.T)/(np.maximum(np.linalg.norm(u,axis=1)[:,None]*np.linalg.norm(v,axis=1)[None],1e-9))
    angle=1-np.clip(dot,0,1)
    angle[(np.linalg.norm(u,axis=1)<.025)[:,None]&(np.linalg.norm(v,axis=1)<.025)[None]]=0
    length=np.abs(la[:,None]-lb[None])
    wa=la/la.sum();wb=lb/lb.sum()
    C=(2.2*pos+.24*angle+.5*length)*(wa[:,None]+wb[None,:])*.5
    m,n=len(a),len(b);cost=np.full((m+n,m+n),1e3)
    cost[:m,:n]=C;cost[:m,n:]=np.diag(.48*wa)+np.where(np.eye(m),0,1e3)
    cost[m:,:n]=np.diag(.48*wb)+np.where(np.eye(n),0,1e3);cost[m:,n:]=0.
    r,c=linear_sum_assignment(cost)
    return float(cost[r,c].sum())

class Index:
    def __init__(self,chars,offsets,data,features,archive_sha):
        self.chars=chars;self.offsets=offsets;self.data=data;self.features=features;self.archive_sha=archive_sha
        self.lookup={c:i for i,c in enumerate(chars)}
    def get(self,i,variant):return self.data[self.offsets[i,variant,0]:self.offsets[i,variant,1]]
    @classmethod
    def build(cls,archive,cache):
        digest=sha256(archive);cache=Path(cache)
        if cache.exists():
            z=np.load(cache,allow_pickle=False)
            if str(z['sha'])==digest and int(z['version'])==VERSION:
                return cls(z['chars'].tolist(),z['offsets'],z['data'],z['features'],digest)
        templates=load_templates(archive);chars=[];offsets=[];features=[];data=[];start=0
        for c,paths in templates.items():
            vs=[vectors(paths),template_graph(paths)]
            pair=[]
            for v in vs:
                pair.append([start,start+len(v)]);data.append(v);start+=len(v)
                features.append(embedding(v))
            chars.append(c);offsets.append(pair)
            if len(chars)%1000==0:print('indexed',len(chars),flush=True)
        data=np.concatenate(data);offsets=np.asarray(offsets,np.int32);features=np.asarray(features,np.float32)
        tmp=cache.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,chars=np.array(chars),offsets=offsets,data=data,features=features,sha=digest,version=VERSION)
        tmp.replace(cache)
        return cls(chars,offsets,data,features,digest)
    def search(self,v,k=6,shortlist=128):
        t=time.perf_counter();f=embedding(v)
        sim=(self.features@f).reshape(-1,2)
        best=sim.max(1);n=min(shortlist,len(best))
        cand=np.argpartition(-best,n-1)[:n];cand=cand[np.argsort(-best[cand],kind='stable')]
        t1=time.perf_counter()
        result=[]
        for i in cand:
            sc=min(.65*assignment(v,self.get(i,j))+.35*(1-float(sim[i,j])) for j in (0,1))
            result.append((self.chars[i],sc,float(best[i])))
        result.sort(key=lambda a:(a[1],a[0]))
        return result[:k], [self.chars[i] for i in cand], {'coarse_ms':(t1-t)*1e3,'rerank_ms':(time.perf_counter()-t1)*1e3}

def reconstruct_ranked(mask,box,archive,char,t0=0.,pressure_ref=None):
    """Recognition and stroke-order reconstruction stay separate.
    Candidate comes from this module, never from the scoring ground truth."""
    from .jpstroke import coord_norm,norm_strokes,N,reconstruct_stroke,stroke_points
    from scipy.spatial import cKDTree
    x,y,X,Y=box;roi=np.pad(mask[y:Y,x:X],1);sk=thin(roi)
    p,r,c,e,d=graph(sk);edt=ndi.distance_transform_edt(roi)
    _,center,factor=coord_norm(p)
    raw=load_templates(archive,char)[char];used=np.zeros(len(p),int);ordered=[];t=t0
    junction=cKDTree(p[d>=3]) if (d>=3).any() else None
    pressure_ref=pressure_ref or max(1.,float(np.percentile(2*edt[sk],95)))
    for i,template in enumerate(norm_strokes(raw),1):
        guide=(template-(N-1)/2)/factor+center
        fragments,score=reconstruct_stroke(guide,p,r,c,e,d,used,factor)
        for f in fragments:used[np.unique(f)]+=1
        pts,t=stroke_points(fragments,p,edt,(x-1,y-1),factor,pressure_ref,140.,.12,t,junction)
        matched=np.vstack([p[f] for f in fragments]) if len(fragments) else np.empty((0,2))
        residual=float(cKDTree(matched).query(guide)[0].mean()*factor) if len(matched) else float(N)
        ordered.append(dict(stroke_index=i,fragments=pts,gap_count=max(0,len(fragments)-1),route_score=score,template_residual_normalized_px=residual,status='review_gap' if len(fragments)>1 else ('review_geometry' if residual>4.5 else 'provisional')))
        t+=.08
    return dict(bbox_px=box,character=None,best_candidate=char,recognition_status='review',strokes=ordered,skeleton_coverage=float((used>0).mean())),t

def main():
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--archive',default='kanjivg.zip');p.add_argument('--index',default='vector_index.npz');p.add_argument('--boxes');p.add_argument('--orientation',choices=['horizontal','vertical'],default='horizontal');p.add_argument('--output',default='vector_result.json');p.add_argument('--reconstruct-out',help='optional candidate-guided output; all hypotheses marked review');p.add_argument('--rank-mode',choices=['combined','soft','hybrid','assignment','coarse_only'],default='combined')
    args=p.parse_args();idx=Index.build(args.archive,args.index);im,mask,_=read_mask(args.image)
    if args.rank_mode=='combined':
        from .combined_compare import CombinedIndex
        combined=CombinedIndex(idx,Path(args.index).with_name(Path(args.index).stem+'_aspect.npz'))
    elif args.rank_mode!='assignment':
        from .flexible_match import FlexibleIndex
        flex=FlexibleIndex(idx)
    boxes=json.load(open(args.boxes)) if args.boxes else None
    if isinstance(boxes,dict):boxes=boxes['boxes']
    out=[];reconstructed=[];t0=0.
    bs=segment(mask,args.orientation,boxes=boxes)
    widths=[]
    for x,y,X,Y in bs:
        roi=np.pad(mask[y:Y,x:X],1);sk=thin(roi);widths.extend((2*ndi.distance_transform_edt(roi)[sk]).tolist())
    ref=float(np.percentile(widths,95)) if widths else 1.
    for b in bs:
        x,y,X,Y=b;v=image_vectors(mask[y:Y,x:X])
        if args.rank_mode=='combined':rank,_,timing=combined.query(v)
        elif args.rank_mode=='assignment':rank,_,timing=idx.search(v)
        else:
            ranks,timing=flex.query(v,k=6,modes=(args.rank_mode,))
            # Soft/hybrid score is not a calibrated probability.
            scores=(idx.features@embedding(v)).reshape(-1,2).max(1)
            rank=[(c,s,float(scores[idx.lookup[c]])) for c,s in ranks[args.rank_mode]]
        out.append(dict(bbox_px=b,vector_set=v.tolist(),candidates=[dict(char=c,score=s,coarse_similarity=f) for c,s,f in rank],timing=timing))
        if args.reconstruct_out:
            g,t0=reconstruct_ranked(mask,b,args.archive,rank[0][0],t0,ref);g['candidates']=out[-1]['candidates'];reconstructed.append(g);t0+=.12
    if args.reconstruct_out:
        from .jpstroke import output_files
        output_files(im,dict(schema_version=2,dictionary=LICENSE,pressure_is_estimated=True,speed_and_time_are_synthetic=True,recognition_warning='Unvalidated recognition hypotheses; not actual pen order.',glyphs=reconstructed),args.reconstruct_out)
    Path(args.output).write_text(json.dumps(dict(schema=VERSION,rank_mode=args.rank_mode,dictionary=LICENSE,coordinates='normalized x right, y down; start nearest top left',vectors_columns=['x','y','dx','dy','arc_length','source_path_id'],glyphs=out),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
