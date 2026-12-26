"""Fixed-crop real brush comparison of prior retrieval and spatial relation review."""
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from handstroke.jpstroke import read_mask,bounding,sha256
from handstroke.vector_match import Index
from handstroke.combined_compare import CombinedIndex
from handstroke.retrace_hypotheses import RetraceIndex
from handstroke.segmentation import VectorScoreAdapter
from handstroke.relation_index import RelationIndex
from handstroke.stroke import fuse
from handstroke.glyph_budget import GlyphReview

def rank(q,c):return next((i+1 for i,z in enumerate(q)if z['char']==c),None)
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('cache',type=Path);p.add_argument('old24',type=Path);p.add_argument('li10',type=Path);p.add_argument('--structured',action='store_true');p.add_argument('--wen',action='store_true');a=p.parse_args()
 B=a.base;I=a.cache;idx=Index.build(I/'kanjivg.zip',I/'vector_index.npz');v=VectorScoreAdapter(RetraceIndex(CombinedIndex(idx,I/'aspect_features.npz')));t=time.monotonic();R=RelationIndex(idx);build=time.monotonic()-t
 print('index',len(idx.chars),R.F.shape,build,flush=True);(B/'evidence'/('index-structured-info.json'if a.structured else 'index-info.json')).write_text(json.dumps(dict(chars=len(idx.chars),shape=list(R.F.shape),seconds=build,archive_sha=idx.archive_sha)))
 groups=[]
 for base,name,fn in [(a.old24,'dev24','frozen-couplets.json'),(a.li10,'dev10','frozen-li.json')]:
  rows=json.load(open(base/'evidence'/fn))
  groups.extend((base/'sources'/r['file'],r['label'],name,r['file'])for r in rows)
 fresh=json.load(open(B/'evidence/frozen-brush-holdout.json'))['records']
 groups.extend((B/'sources'/r['file'],r['label'],'new-'+r['author'],r['file'])for r in fresh)
 if a.wen:
  fresh2=json.load(open(B/'evidence/frozen-wen-holdout.json'))['records'];groups.extend((B/'sources'/r['file'],r['label'],'new-Wen',r['file'])for r in fresh2)
 rows=[]
 for n,(path,c,g,f) in enumerate(groups):
  _,raw,_=read_mask(path,polarity='dark-ink',min_area=1);_,m,_=read_mask(path,polarity='dark-ink');Image.fromarray((~raw).astype(np.uint8)*255).save(B/'sources'/f'raw-{n:03d}.png');b=bounding(m,(0,0,m.shape[1],m.shape[0]));x,y,X,Y=b;z=m[y:Y,x:X]
  dd=B/'sources'/f'working-{n:03d}.png';Image.fromarray((~z).astype(np.uint8)*255).save(dd)
  if g.startswith('dev'):shutil.copy(path,B/'sources'/f'dev-{n:03d}.png')
  t=time.monotonic();old=v.query(z);ot=time.monotonic()-t;legacy=old.get('candidates',[])
  try:
   rr,coarse,union,counters=R.query(z,old,structured=a.structured)
   status='review'
  except GlyphReview as ex:rr=[];coarse=[];union=0;counters=ex.details;status='review_budget'
  fused=fuse(legacy,rr,weight=.35,k=150);fused50=fuse(legacy,rr,weight=.50,k=150)
  o=dict(n=n,group=g,source=f,label=c,source_sha256=sha256(path),ink_pixels=int(z.sum()),raw_ink_pixels=int(raw.sum()),uncertain_removed_pixels=int((raw&~m).sum()),status=status,dictionary=c in idx.lookup,old_rank=rank(legacy,c),coarse_rank=coarse.index(c)+1 if c in coarse else None,relation_rank=rank(rr,c),fused35_rank=rank(fused,c),fused50_rank=rank(fused50,c),old_top=legacy[:5],relation_top=rr[:5],fused35_top=fused[:5],fused50_top=fused50[:5],truth_relation=next((q for q in rr if q['char']==c),None),old_seconds=ot,relation_seconds=time.monotonic()-t-ot,candidate_union=union,counters=counters)
  if a.wen and g=='new-Wen':
   try:
    bas,base_coarse,_,_=R.query(z,old,structured=False)
    o['unstructured_rank']=rank(bas,c);o['unstructured_coarse_rank']=base_coarse.index(c)+1 if c in base_coarse else None
    o['unstructured_fused35_rank']=rank(fuse(legacy,bas,weight=.35,k=150),c);o['unstructured_top']=bas[:5]
   except GlyphReview:o['unstructured_rank']=None
  rows.append(o);(B/'evidence'/('recognition-structured.json'if a.structured else 'recognition.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2));print(n,g,c,o['old_rank'],o['coarse_rank'],o['relation_rank'],o['fused35_rank'],o['fused50_rank'],round(o['relation_seconds'],2),flush=True)
if __name__=='__main__':main()
