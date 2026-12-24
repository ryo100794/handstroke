from .vector_match import *
from .flexible_match import points,soft_match
# Keep original geometry for fine match. A second aspect-normalised view
# is only used for retrieval, to avoid overpenalising handwriting stretch.
def separate(v):
    v=v.copy();a=v[:,:2];b=a+v[:,2:4];p=np.vstack((a,b));lo=p.min(0);span=np.maximum(np.ptp(p,axis=0),.15)
    old=np.maximum(np.linalg.norm(v[:,2:4],axis=1),1e-6)
    v[:,:2]=(a-lo)/span;v[:,2:4]/=span
    v[:,4]*=np.clip(np.linalg.norm(v[:,2:4],axis=1)/old,.75,6)
    return v
class CombinedIndex:
 def __init__(self,idx,cache_file='aspect_features.npz'):
    self.idx=idx;self.cache={};fpath=Path(cache_file)
    if fpath.exists():
        with np.load(fpath,allow_pickle=False) as d:
            valid=str(d['sha'])==idx.archive_sha and int(d['version'])==VERSION and d['features'].shape==idx.features.shape
            if valid:self.features=d['features'];return
    self.features=np.stack([embedding(separate(idx.get(i,j))) for i in range(len(idx.chars)) for j in range(2)])
    tmp=fpath.with_suffix('.tmp.npz');np.savez_compressed(tmp,features=self.features,sha=idx.archive_sha,version=VERSION);tmp.replace(fpath)
 def query(self,v,k=6,shortlist=128):
    idx=self.idx;t=time.perf_counter();f=embedding(v);g=embedding(separate(v))
    a=(idx.features@f).reshape(-1,2);b=(self.features@g).reshape(-1,2);sim=.6*a+.4*b
    best=sim.max(1);n=min(shortlist,len(best));cand=np.argpartition(-best,n-1)[:n];t1=time.perf_counter()
    pa=points(v);scores=[]
    for i in cand:
        sc=[]
        for j in (0,1):
            key=(int(i),j)
            if key not in self.cache:self.cache[key]=points(idx.get(i,j))
            d=soft_match(pa,self.cache[key]);sc.append(.75*(1-float(sim[i,j]))+.25*min(d/.35,1.))
        scores.append((idx.chars[i],min(sc),float(best[i])))
    scores.sort(key=lambda a:(a[1],a[0]))
    return scores[:k], [idx.chars[i] for i in cand], dict(coarse_ms=(t1-t)*1000,rerank_ms=(time.perf_counter()-t1)*1000)

def main():
 idx=Index.build('kanjivg.zip','vector_index.npz')
 combined=CombinedIndex(idx)
 rows=json.load(open('benchmark.json'))['rows'];cache={}
 for r in rows:
    v=np.array(r['vectors'],np.float32)
    scores,cand,timing=combined.query(v,k=10)
    r['combined_rankings']=[(c,s) for c,s,_ in scores];r['combined_timing']=timing;r['combined_shortlist']=r['reference'] in cand
 report={}
 for group,s in [('real',[r for r in rows if r['sample'] in ['classic','kana'] and r['available']]),('synthetic',[r for r in rows if r['sample'].startswith('demo') and r['available']])]:
    scores=[[c for c,_ in r['combined_rankings']] for r in s]
    report[group]=dict(n=len(s),top1=sum(r['reference']==a[0] for r,a in zip(s,scores)),top6=sum(r['reference'] in a[:6] for r,a in zip(s,scores)),top10=sum(r['reference'] in a for r,a in zip(s,scores)),shortlist_recall=sum(r['combined_shortlist'] for r in s),median_coarse_ms=float(np.median([r['combined_timing']['coarse_ms'] for r in s])),median_rerank_ms=float(np.median([r['combined_timing']['rerank_ms'] for r in s])))
 Path('combined_benchmark.json').write_text(json.dumps(dict(summary=report,rows=rows),ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
