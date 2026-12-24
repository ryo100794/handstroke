"""Compare fixed ROI masks without supplying labels to recognition.
Use --fixture JSON to specify image files and boxes, optionally known page
reference. Defaults are intentionally not tied to local/private paths.
"""
import argparse,json,time,unicodedata
from pathlib import Path
import numpy as np
from PIL import Image
from handstroke.jpstroke import read_mask
from handstroke.vector_match import Index,embedding
from handstroke.combined_compare import CombinedIndex,separate
from handstroke.retrace_hypotheses import RetraceIndex
from handstroke.glyph_budget import GlyphReview

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--fixture',required=True);p.add_argument('--output',required=True)
 p.add_argument('--archive',required=True);p.add_argument('--index',required=True);p.add_argument('--aspect',required=True)
 p.add_argument('--scoring',choices=['legacy','geometry','geometry_strong','geometry_coalesced','geometry_isolated'],required=True)
 p.add_argument('--retrieval',choices=['legacy','expanded','relational','diverse'],default='legacy');p.add_argument('--geometry-index');a=p.parse_args()
 index=Index.build(a.archive,a.index); combined=CombinedIndex(index,a.aspect)
 model=RetraceIndex(combined,scoring=a.scoring,retrieval=a.retrieval,geometry_index=a.geometry_index)
 cfg=json.load(open(a.fixture)); records=[]
 for doc in cfg['documents']:
    image=Path(doc['image']);image=image if image.is_absolute() else Path(a.fixture).parent/image
    if doc.get('frozen_mask'): mask=np.asarray(Image.open(image).convert('L'))<128
    else: _,mask,_=read_mask(image,polarity=doc.get('polarity','dark-ink'))
    if doc.get('boxes'): boxes=doc['boxes']
    else:
       ys,xs=np.nonzero(mask);boxes=[[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]]
    for i,(x,y,X,Y) in enumerate(boxes):
       roi=mask[y:Y,x:X]; t=time.perf_counter()
       label=doc.get('labels',[None]*len(boxes))[i]
       try:
          r=model.query(roi,k=50)
          elapsed=time.perf_counter()-t
          # Labels are used here ONLY to measure retrieval after the actual
          # search.  Compute all-dictionary rank, independently of fine score.
          union=label in r['union_chars'] if label else None
          coarse_rank=None
          if label in index.lookup:
             v=[np.array(h['vectors'],np.float32) for h in r['hypotheses']]
             f=np.stack([embedding(x) for x in v]);g=np.stack([embedding(separate(x)) for x in v])
             similarity=(.6*(f@index.features.T)+.4*(g@combined.features.T)).reshape(len(v),-1,2)
             if a.retrieval=='relational':similarity=model.coarse_index.blend(v,similarity)
             sim=similarity.max(2)
             ci=index.lookup[label];coarse_rank=int(np.min((sim>sim[:,ci,None]).sum(1)+1))
          rec=dict(document=doc['name'],index=i,source_label=label,box=[x,y,X,Y],top=r['candidates'],union_size=r['union_size'],coarse_in_union=union,coarse_best_rank=coarse_rank,profile=a.scoring,retrieval=a.retrieval,elapsed_s=elapsed,timing_ms=r['timing_ms'],work_counters=r['work_counters'],hypothesis_count=len(r['hypotheses']),trajectory_ranking=r['trajectory_ranking'][:3])
       except GlyphReview as e: rec=dict(document=doc['name'],index=i,source_label=label,box=[x,y,X,Y],top=[],profile=a.scoring,review=e.details,elapsed_s=time.perf_counter()-t)
       records.append(rec)
       print(doc['name'],i,label,rec['top'][0]['char'] if rec['top'] else 'REVIEW',round(rec['elapsed_s'],2),flush=True)
       Path(a.output).write_text(json.dumps(dict(profile=a.scoring,records=records),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
