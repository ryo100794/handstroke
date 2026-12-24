"""Many-to-many soft vector matching; handles fragmented strokes.
Independent candidate generation in vector_match, no reference labels used."""
import numpy as np
from scipy.spatial.distance import cdist
from collections import OrderedDict
from .vector_match import *

def points(v):
    ns=np.maximum(1,np.ceil(np.maximum(v[:,4],np.linalg.norm(v[:,2:4],axis=1))/.055).astype(int))
    i=np.repeat(np.arange(len(v)),ns);base=np.repeat(np.cumsum(ns)-ns,ns)
    t=(np.arange(len(i))-base+.5)/ns[i];q=v[i]
    xy=q[:,:2]+t[:,None]*q[:,2:4]
    ang=2*np.arctan2(q[:,3],q[:,2]);direc=np.c_[np.cos(ang),np.sin(ang)]*.07
    direc[np.linalg.norm(q[:,2:4],axis=1)<.025]=0
    weights=np.maximum(q[:,4],.035)/ns[i]
    return np.column_stack([xy,direc]),weights/weights.sum()
def soft_match(a,b):
    pa,wa=a;pb,wb=b;d=cdist(pa,pb)
    return .5*(wa@d.min(1)+wb@d.min(0))
class FlexibleIndex:
    def __init__(self,idx):
        self.idx=idx
        self.cache=OrderedDict()
    def query(self,v,k=10,shortlist=128,modes=('coarse_only','soft','hybrid')):
        t=time.perf_counter();q=embedding(v);idx=self.idx
        sim=(idx.features@q).reshape(-1,2);best=sim.max(1)
        n=min(shortlist,len(best));cand=np.argpartition(-best,n-1)[:n]
        t1=time.perf_counter();a=points(v);out=[]
        for i in cand:
            vv=[]
            for j in (0,1):
                key=(int(i),j)
                if key not in self.cache:
                    self.cache[key]=points(idx.get(i,j))
                    if len(self.cache)>12000:self.cache.popitem(last=False)
                else:self.cache.move_to_end(key)
                # 0.35 mean normalised positions corresponds to maximum meaningful error in fine match.
                d=soft_match(a,self.cache[key])
                vv.append((1-float(sim[i,j]),d,assignment(v,idx.get(i,j)) if 'hybrid' in modes else 0.))
            out.append((idx.chars[i],vv))
        # Fixed weights: coarse shape dominates. Fragmented skeletons cannot
        # demand exactly one recorded pen line per observed skeleton line.
        # All ranking variants are recorded; exploratory comparison only.
        schemes={'coarse_only':lambda h,d,a:h,
            'soft':lambda h,d,a:.75*h+.25*min(d/.35,1.),
            'hybrid':lambda h,d,a:.70*h+.20*min(d/.35,1.)+.10*a}
        ranks={name:sorted([(c,min(fn(*v) for v in vv)) for c,vv in out],key=lambda z:(z[1],z[0]))[:k] for name,fn in schemes.items() if name in modes}
        return ranks,dict(coarse_ms=(t1-t)*1000,rerank_ms=(time.perf_counter()-t1)*1000)
def benchmark():
    idx=Index.build('kanjivg.zip','vector_index.npz');f=FlexibleIndex(idx);rows=json.load(open('benchmark.json'))['rows']
    for r in rows:
        ranks,t=f.query(np.array(r['vectors'],np.float32));r['flexible_rankings']=ranks;r['flexible_timing']=t
    report={}
    for split,subset in [('real',[r for r in rows if r['sample'] in ['classic','kana'] and r['available']]),('synthetic',[r for r in rows if r['sample'].startswith('demo') and r['available']])]:
        report[split]={}
        for scheme in ['coarse_only','soft','hybrid']:
            a=[[c for c,_ in r['flexible_rankings'][scheme]] for r in subset]
            report[split][scheme]=dict(n=len(a),top1=sum(r['reference']==x[0] for r,x in zip(subset,a)),top6=sum(r['reference'] in x[:6] for r,x in zip(subset,a)),top10=sum(r['reference'] in x for r,x in zip(subset,a)))
    report['timing']={'median_ms':float(np.median([r['flexible_timing']['rerank_ms'] for r in rows])),'cache_entries':len(f.cache)}
    Path('flexible_benchmark.json').write_text(json.dumps(dict(summary=report,rows=rows),ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':benchmark()
