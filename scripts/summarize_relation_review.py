"""Closed-set rank comparison and explicit abstention; no correctness-dependent gating."""
import argparse,json
from pathlib import Path
import collections,numpy as np
def gate(row,strong=False):
 a=row.get('old_top',[]);b=row.get('relation_top',[])
 if not a or not b or a[0]['char']!=b[0]['char']:return None
 if strong:
    if len(a)<2 or len(b)<2:return None
    # Fixed conservative score margins, not a calibrated probability.
    if float(a[1]['score'])-float(a[0]['score'])<.02:return None
    if float(b[1]['total'])-float(b[0]['total'])<.015:return None
 return a[0]['char']
def run(base):
 prior=json.load(open(base/'evidence/recognition.json'));now=json.load(open(base/'evidence/recognition-structured.json'));out={}
 for g in sorted({r['group']for r in now}):
    r=[z for z in now if z['group']==g];p=[z for z in prior if z['group']==g];s={}
    for tag,row in [('structured',r),('original_relation',p)]:
        if not row:continue
        s[tag]={k:dict(top1=sum(z.get(k)==1 for z in row),top5=sum(z.get(k) is not None and z[k]<=5 for z in row),candidate=sum(z.get(k)is not None for z in row)) for k in ['old_rank','coarse_rank','relation_rank','fused35_rank','fused50_rank']}
    if g=='new-Wen':s['plain_heldout']={k:dict(top1=sum(z.get(k)==1 for z in r),top5=sum(z.get(k)is not None and z[k]<=5 for z in r))for k in ['unstructured_rank','unstructured_fused35_rank']}
    for strong in [False,True]:
        q=[(z,gate(z,strong))for z in r];accepted=[(z,c)for z,c in q if c is not None];correct=sum(z['label']==c for z,c in accepted);s['strong_agreement'if strong else 'agreement']=dict(accepted=len(accepted),correct=correct,total=len(r),coverage=len(accepted)/len(r),precision=correct/len(accepted)if accepted else None)
    s.update(n=len(r),dictionary_covered=sum(z['dictionary']for z in r),median_relation_seconds=float(np.median([z['relation_seconds']for z in r])),max_union=max(z['candidate_union']for z in r),budget=sum(z['status']=='review_budget'for z in r),raw_foreground=sum(z['raw_ink_pixels']for z in r),working_foreground=sum(z['ink_pixels']for z in r),uncertain=sum(z['uncertain_removed_pixels']for z in r))
    out[g]=s
 (base/'evidence/summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);a=p.parse_args();run(a.base)
