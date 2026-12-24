#!/usr/bin/env python3
"""Fixed real scanned-crop segmentation comparison, not a genuine handwritten sentence.

Source crops remain local. Development row is the prior known 6-crop row.
Fresh evaluation = paper samples never used in previous 100-image test.
Reference boxes come from placement of each crop, not recognition labels.
"""
import argparse, io, json, zipfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from handstroke.jpstroke import read_mask,segment,bounding
from handstroke.vector_match import Index
from handstroke.combined_compare import CombinedIndex
from handstroke.retrace_hypotheses import RetraceIndex
from handstroke.segmentation import VectorScoreAdapter,segment_scored,SegmentationConfig
from benchmark_images import normalized,sha,SRC,MAP
from handstroke.jpstroke import KVG_SHA
# Declared before test. Normal rows 96-pixel pitch; close rows 12, 18, 25-pixel
# physical ink gaps. Separate scans (sample 1/14/2/15/3/16), none 0 or 13.
ROWS=[
 ('known_development',0,'A I U E O KA',96,False),
 ('fresh_normal_1',1,'I KI KO SA SHI',96,False),
 ('fresh_normal_2',14,'NU NE HA BA PI',96,False),
 ('fresh_normal_3',2,'U TSU FU RI RO',96,False),
 ('fresh_close_1',15,'I KO NI HE RI',12,True),
 ('fresh_close_2',3,'A I KA KI SA',18,True),
 ('fresh_close_3',16,'HA HI MI MU ME',25,True),
]
def match_boxes(ref,pred):
    a=set(map(tuple,ref));b=set(map(tuple,pred));exact=len(a&b)
    def intersects(p,r):return min(p[2],r[2])>max(p[0],r[0]) and min(p[3],r[3])>max(p[1],r[1])
    splits=sum(sum(intersects(p,r) for p in pred)>1 for r in ref)
    merges=sum(sum(intersects(p,r) for r in ref)>1 for p in pred)
    return dict(reference=len(ref),predicted=len(pred),exact_box=exact,split_reference=splits,merged_prediction=merges,exact_line=list(map(tuple,ref))==list(map(tuple,pred)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--paper',required=True);p.add_argument('--archive',required=True);p.add_argument('--work',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    assert sha(a.paper)==SRC['paper']['sha'];assert sha(a.archive)==KVG_SHA
    work=Path(a.work);work.mkdir(parents=True,exist_ok=True)
    model=RetraceIndex(CombinedIndex(Index.build(a.archive,str(work/'vector_index.npz')),str(work/'aspect_features.npz')))
    adapter=VectorScoreAdapter(model);r=[]
    cfg=SegmentationConfig()
    with zipfile.ZipFile(a.paper) as z:
      for name,sample,labels,dist,close in ROWS:
        labels=labels.split();canvas=Image.new('L',(len(labels)*110+20,100),255);cells=[];x=10
        for i,lab in enumerate(labels):
            im=normalized(Image.open(io.BytesIO(z.read(f'kana{lab}{sample}.jpg'))))
            # Actual final threshold can vary across a row; take the ink bounds
            # from the same binary mask after composition within cell limits.
            if close:
                tmp=work/'cell.png';im.save(tmp);_,m,_=read_mask(tmp);u,v,U,V=bounding(m,(0,0,80,80));im=im.crop((u,v,U,V));y=50-im.height//2
                canvas.paste(im,(x,y));cells.append((x,0,x+im.width,100));x+=im.width+dist
            else:
                x=i*dist+8;canvas.paste(im,(x,10));cells.append((i*dist,0,(i+1)*dist,100))
        path=work/(name+'.png');canvas.save(path);_,mask,_=read_mask(path)
        ref=[bounding(mask,b) for b in cells]
        assert all(b is not None for b in ref)
        base=segment(mask);start=time.perf_counter();new,diag=segment_scored(mask,adapter,config=cfg);elapsed=(time.perf_counter()-start)*1e3
        def labels_for(boxes):return [adapter(mask[y:Y,x:X])[1] for x,y,X,Y in boxes]
        row=dict(name=name,sample=sample,source_files=[f'kana{x}{sample}.jpg' for x in labels],reference_labels=[MAP[x] for x in labels],reference_boxes=ref,baseline_boxes=base,new_boxes=new,baseline=match_boxes(ref,base),new=match_boxes(ref,new),baseline_labels=labels_for(base),new_labels=labels_for(new),reference_box_labels=labels_for(ref),elapsed_ms=elapsed,segmentation_diagnostics=diag)
        r.append(row);print(name,row['baseline'],row['new'],row['new_labels'],flush=True)
        Path(a.output).write_text(json.dumps(dict(config=cfg.__dict__,rows=r,paper_sha=sha(a.paper),kanjivg_sha=sha(a.archive),notes='new samples only after known development row; placement of independent scanned crops, no raw image redistribution; not true continuous writing'),ensure_ascii=False,indent=2))
    fresh=r[1:];summary={}
    for mode in ('baseline','new'):
        summary[mode]={k:sum(x[mode][k] for x in fresh) for k in ('reference','predicted','exact_box','split_reference','merged_prediction','exact_line')}
    out=json.loads(Path(a.output).read_text());out['fresh_summary']=summary
    Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
