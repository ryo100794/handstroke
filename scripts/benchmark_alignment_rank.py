"""Train nonnegative ranking on existing diagnostic glyphs only; then test untouched cells."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from handstroke.jpstroke import read_mask,bounding
from handstroke.vector_match import Index
from handstroke.combined_compare import CombinedIndex
from handstroke.retrace_hypotheses import RetraceIndex
from handstroke.segmentation import VectorScoreAdapter
from handstroke.relation_index import RelationIndex
from handstroke.stroke import InkIndex,fuse
from handstroke.alignment_rank import AlignmentRanker,fit,rank
from handstroke.glyph_budget import GlyphReview
def rnk(v,c):return next((i+1 for i,q in enumerate(v)if q['char']==c),None)
def summarize(row,model):
 c=row['label'];cs=row['candidates'];res=rank(cs,model);al=sorted(cs,key=lambda z:(z['alignment_distance'],z['char']));rel=sorted(cs,key=lambda z:(z['relation_rank_number'],z['char']))
 old=[{'char':z['char']}for z in row['old']];rr=fuse(old,rel,.5,150)
 a=fuse(old,al,.5,150)
 return dict(id=row['id'],group=row['group'],label=c,old_rank=rnk(old,c),relation_rank=rnk(rel,c),relation_fusion=rnk(rr,c),alignment_rank=rnk(al,c),alignment_fusion=rnk(a,c),learned_rank=rnk(res,c),candidate_union=len(cs),truth_in_union=any(x['char']==c for x in cs),old_top=old[:5],alignment_top=al[:5],learned_top=res[:5],relation_top=rel[:5],seconds=row['seconds'],status=row['status'])
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('cache',type=Path);p.add_argument('dev',type=Path);a=p.parse_args();B=a.base;I=a.cache;idx=Index.build(I/'kanjivg.zip',I/'vector_index.npz');v=VectorScoreAdapter(RetraceIndex(CombinedIndex(idx,I/'aspect_features.npz')));t=time.monotonic();rel=RelationIndex(idx);ink=InkIndex(I/'kanjivg.zip',idx.chars,I/'ink_index.npz');R=AlignmentRanker(ink,rel);print('index build',time.monotonic()-t,flush=True)
 dev=json.load(open(a.dev/'evidence/recognition-structured.json'));new=json.load(open(B/'evidence/frozen-alignment-holdout.json'))['records']
 def retrieve(m,label,group,id,expected=None):
    t=time.monotonic();old=v.query(m);status='review';union=0
    if expected is not None:
        # Verify the same old top5, not just truth rank.
        assert [x['char']for x in old.get('candidates',[])[:5]]==[x['char']for x in expected['old_top']],id
    try:cs,union,counts=R.candidates(m,old)
    except GlyphReview as e:cs=[];counts=e.details;status='review_budget'
    r=dict(id=id,label=label,group=group,old=old.get('candidates',[]),candidates=cs,union=union,counters=counts,status=status,seconds=time.monotonic()-t)
    (B/'evidence'/f'{id}-features.json').write_text(json.dumps(r,ensure_ascii=False))
    print(id,group,label,'legacy',rnk(r['old'],label),'union',union,'present',any(z['char']==label for z in cs),'sec',round(r['seconds'],2),flush=True)
    return r
 train=[]
 for z in dev:
    path=a.dev/'sources'/f"working-{z['n']:03d}.png";m=np.asarray(Image.open(path))<128;train.append(retrieve(m,z['label'],z['group'],f"dev-{z['n']:03d}",z))
 # Cross-validation by previous source group. No holdout data have been loaded.
 cv=[]
 for g in sorted({r['group']for r in train}):
    fitmodel=fit([r for r in train if r['group']!=g]);cv.extend(summarize(r,fitmodel)for r in train if r['group']==g)
 (B/'evidence/dev-cv.json').write_text(json.dumps(cv,ensure_ascii=False,indent=2));model=fit(train);(B/'evidence/frozen-model.json').write_text(json.dumps(model,indent=2));print('training frozen',model,flush=True)
 hold=[]
 for i,r in enumerate(new):
    path=B/'sources'/r['file'];_,raw,_=read_mask(path,polarity='dark-ink',min_area=1);_,m,_=read_mask(path,polarity='dark-ink');Image.fromarray((~raw).astype(np.uint8)*255).save(B/'sources'/f'raw-{i:02d}.png');b=bounding(m,(0,0,m.shape[1],m.shape[0]));x,y,X,Y=b;m=m[y:Y,x:X];Image.fromarray((~m).astype(np.uint8)*255).save(B/'sources'/f'working-{i:02d}.png')
    z=retrieve(m,r['label'],'hold-'+r['author'],f'hold-{i:02d}');q=summarize(z,model);q['raw_pixels']=int(raw.sum());q['working_pixels']=int(m.sum());q['uncertain_pixels']=int(raw.sum()-m.sum());hold.append(q)
    (B/'evidence/holdout.json').write_text(json.dumps(hold,ensure_ascii=False,indent=2));print('rank',r['label'],q['old_rank'],q['relation_rank'],q['alignment_rank'],q['learned_rank'],flush=True)
if __name__=='__main__':main()
