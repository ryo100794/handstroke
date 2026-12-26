"""Independent ordered-coordinate fixture and real brush auto-label review."""
import argparse,json,hashlib,time,shutil
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import numpy as np
from PIL import Image
from benchmark_independent import parse_tdic,raster,choose
from handstroke.vector_match import Index
from handstroke.combined_compare import CombinedIndex
from handstroke.retrace_hypotheses import RetraceIndex
from handstroke.segmentation import VectorScoreAdapter
from handstroke.jpstroke import read_mask,bounding
from handstroke.ordered_route_candidates import review,arc_sample

def select(data,index):
    excluded=set('口十永日月田未末土士天水名立形')
    excluded.update(x['char'] for x in choose(data,index.lookup))
    out=[]
    for lo,hi in [(2,4),(5,7),(8,10)]:
        c=sorted([x for x,q in data.items()if x not in excluded and x in index.lookup and lo<=len(q)<=hi and 0x4e00<=ord(x)<=0x9fff],key=lambda x:hashlib.sha256(('ordered-route-holdout:'+x).encode()).hexdigest())
        for x in c[:8]:out.append(dict(char=x,count=len(data[x]),width=3 if len(out)%2==0 else 5))
    return out
def summarize(r,truth):
    # Exact dictionary index and forward geometry against independently
    # supplied coordinate order. Ground truth never influences routing.
    n=len(truth);out=[]
    for s in r['strokes']:
        base=next(z for z in s['candidates']if z['id']=='existing')
        pref=next(z for z in s['candidates']if z['id']==s['best_id'])
        decision=pref if s['status']=='preferred_review_candidate' else base
        i=s['stroke_index']-1
        def e(c):
            if i>=n or len(c['parts'])!=1 or len(c['parts'][0])<2:return None
            a=arc_sample(np.array(c['parts'][0]));b=arc_sample(truth[i]);f=float(np.linalg.norm(a-b,axis=1).mean()/64);rev=float(np.linalg.norm(a[::-1]-b,axis=1).mean()/64)
            # Correct chronological stroke index and direction plus geometry.
            return dict(forward=f,reverse=rev,good=f<=.15 and f+.005<rev)
        out.append(dict(stroke=i+1,status=s['status'],entry_ambiguous=s['entry_ambiguous'],base=e(base),preferred=e(pref),decision=e(decision),candidate_count=len(s['candidates'])))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('cache',type=Path);p.add_argument('tdic',type=Path);p.add_argument('li',type=Path);a=p.parse_args();B=a.base;arc=a.cache/'kanjivg.zip';idx=Index.build(arc,a.cache/'vector_index.npz');v=RetraceIndex(CombinedIndex(idx,a.cache/'aspect_features.npz'));adapter=VectorScoreAdapter(v)
    data=parse_tdic(a.tdic);sel=select(data,idx);li=json.load(open(a.li/'evidence/frozen-li.json'))
    (B/'evidence/frozen-holdout.json').write_text(json.dumps(dict(tomoe=sel,li=li,truth_used_only_for_evaluation=True,source_order_not_historical_time=True),ensure_ascii=False,indent=2))
    out=[]
    def auto(m):
        b=bounding(m,(0,0,m.shape[1],m.shape[0]));x,y,X,Y=b;q=adapter.query(m[y:Y,x:X]);cs=q.get('candidates',[])
        return cs[0]['char']if cs else None,cs[:5]
    for r in sel:
        m,truth,im=raster(data[r['char']],r['width']);truth=[q-2 for q in truth];name='u%04x'%ord(r['char']);im.save(B/'sources'/f'{name}.png')
        (B/'sources'/f'{name}-truth.json').write_text(json.dumps([q.tolist()for q in truth]))
        t=time.monotonic();label,rank=auto(m);rr=review(m,label,arc);same=label==r['char']
        # Wrong auto label: route score is diagnostic only, not a truth claim.
        st=summarize(rr,truth)if same else []
        # Fixed-label geometry diagnostic separate from the end-to-end result.
        fixed=rr if same else review(m,r['char'],arc)
        o=dict(source='tomoe',id=name,truth=r['char'],recognition=label,recognition_correct=same,top5=rank,auto_strokes=st,fixed_strokes=summarize(fixed,truth),truth_count=len(truth),seconds=time.monotonic()-t)
        (B/'evidence'/f'{name}-auto.json').write_text(json.dumps(rr,ensure_ascii=False))
        if not same:(B/'evidence'/f'{name}-fixed.json').write_text(json.dumps(fixed,ensure_ascii=False))
        out.append(o);(B/'evidence/holdout-results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(name,label,r['char'],len(st),len(o['fixed_strokes']),o['seconds'],flush=True)
    for j,r in enumerate(li):
        src=a.li/'sources'/r['file'];shutil.copy(src,B/'sources'/r['file']);_,m,_=read_mask(src,polarity='dark-ink');label,rank=auto(m);t=time.monotonic();rr=review(m,label,arc);name=f'li-{j:02d}';(B/'evidence'/f'{name}-auto.json').write_text(json.dumps(rr,ensure_ascii=False));o=dict(source='real_brush',id=name,truth=r['label'],recognition=label,recognition_correct=label==r['label'],top5=rank,status=[z['status']for z in rr['strokes']],seconds=time.monotonic()-t)
        out.append(o);(B/'evidence/holdout-results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(name,label,r['label'],o['status'],flush=True)
if __name__=='__main__':main()
