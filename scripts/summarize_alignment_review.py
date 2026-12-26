"""Separate candidate coverage, rank accuracy, and development-only review threshold."""
import argparse,json
from pathlib import Path
import numpy as np
def confidence(r):
 q=r['learned_top']
 if len(q)<5:return None
 a,b,c=q[0]['learned_score'],q[1]['learned_score'],q[4]['learned_score']
 return float((b-a)/max(c-a,1e-9))
def stats(rows):
 s={}
 for k in ['old_rank','relation_rank','relation_fusion','alignment_rank','alignment_fusion','learned_rank']:
    s[k]=dict(top1=sum(r[k]==1 for r in rows),top5=sum(r[k]is not None and r[k]<=5 for r in rows),top50=sum(r[k]is not None and r[k]<=50 for r in rows),present=sum(r[k]is not None for r in rows))
 return dict(n=len(rows),union_covered=sum(r['truth_in_union']for r in rows),rank=s,median_seconds=float(np.median([r['seconds']for r in rows])),max_union=max(r['candidate_union']for r in rows),budget=sum(r['status']=='review_budget'for r in rows))
def threshold(dev):
 # Confidence is a relative gap of the ranked candidate list, not a probability.
 # Choose on leave-group-out dev only, minimum support 10, target empirical .90.
 z=[(confidence(r),r['learned_rank']==1)for r in dev]
 options=[]
 for t in np.linspace(.0,1.,21):
    a=[q for m,q in z if m is not None and m>=t];n=len(a);correct=sum(a)
    if n>=10 and correct/n>=.90:options.append((n,float(t),correct))
 if not options:return dict(threshold=None,accepted=0,correct=0,reason='no development threshold has >=10 cases and 90% empirical top1')
 n,t,c=max(options,key=lambda q:(q[0],-q[1]));return dict(threshold=t,accepted=n,correct=c,reason='development only')
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);a=p.parse_args();B=a.base
 dev=json.load(open(B/'evidence/dev-cv.json'));hold=json.load(open(B/'evidence/holdout.json'));g=threshold(dev);t=g['threshold'];accepted=[r for r in hold if t is not None and confidence(r)is not None and confidence(r)>=t]
 result=dict(dev_cv=stats(dev),holdout=stats(hold),holdout_by_author={k:stats([r for r in hold if r['group']==k])for k in sorted({r['group']for r in hold})},development_only_gate=g,holdout_gate=dict(accepted=len(accepted),correct=sum(r['learned_rank']==1 for r in accepted),total=len(hold),status='review_only_not_calibrated'),source_foreground=dict(raw=sum(r['raw_pixels']for r in hold),working=sum(r['working_pixels']for r in hold),uncertain=sum(r['uncertain_pixels']for r in hold)))
 (B/'evidence/summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
