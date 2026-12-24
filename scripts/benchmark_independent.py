"""Independent-source Tomoe reference paths rendered as masks.
Data are ordered coordinate paths, not timed or pressure-sampled observations.
Development/holdout split by deterministic Unicode hash, fixed before scores.
"""
import hashlib,re,json,csv,time,math,os
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from scipy.optimize import linear_sum_assignment
from handstroke.jpstroke import thin
from handstroke.retrace_hypotheses import RetraceIndex,trajectory_score,sample_fraction
from handstroke.stroke import InkIndex,fuse,walk_rank,S,dict_paths
from handstroke.vector_match import Index,normalize
from handstroke.combined_compare import CombinedIndex

def parse_tdic(p):
    lines=[s.strip() for s in Path(p).read_text().splitlines() if s.strip()];i=0;out={}
    while i<len(lines):
        c=lines[i];i+=1
        if i>=len(lines) or not lines[i].startswith(':'):raise ValueError((i,c))
        n=int(lines[i][1:]);i+=1;paths=[]
        for _ in range(n):
            l=lines[i];i+=1
            a=np.array(re.findall(r'\((-?\d+)\s+(-?\d+)\)',l),dtype=float)
            if len(a)!=int(l.split()[0]):raise ValueError((i,c,l))
            if not len(a):raise ValueError((i,c))
            paths.append(a)
        if n>0 and len(c)==1 and c not in out:out[c]=paths
    return out
def choose(data,chars):
    pool=[c for c in data if c in chars]
    groups={k:[] for k in ('kana','kanji_1_4','kanji_5_8','kanji_9plus')}
    for c in pool:
        n=len(data[c])
        k='kana' if 0x3040<=ord(c)<=0x30ff else 'kanji_1_4' if n<=4 else 'kanji_5_8' if n<=8 else 'kanji_9plus'
        if n>=1:groups[k].append(c)
    sel=[]
    for k,cs in groups.items():
        cs=sorted(cs,key=lambda c:hashlib.sha256(('jpstroke-independent-v05:'+c).encode()).hexdigest())
        assert len(cs)>=20,(k,len(cs))
        for i,c in enumerate(cs[:20]):
            sel.append(dict(char=c,stratum=k,split='dev' if i<8 else 'holdout',width=3 if i%2==0 else 5,stroke_count=len(data[c])))
    return sel
def raster(paths,width=3):
    p=np.concatenate(paths);lo=p.min(0);hi=p.max(0);scale=max(float((hi-lo).max()),1)
    q=[(a-(lo+hi)/2)*64/scale+39.5 for a in paths]
    im=Image.new('L',(80,80),255);d=ImageDraw.Draw(im)
    for a in q:
        xy=[tuple(z) for z in np.rint(a).astype(int)]
        if len(xy)>1:d.line(xy,fill=0,width=width,joint='curve')
        for x,y in xy:d.ellipse([x-width//2,y-width//2,x+width//2,y+width//2],fill=0)
    # RetraceGraph pads the input by exactly 2 pixels.
    return np.asarray(im)<128,[a+2 for a in q],im
def oracle_error(paths,truth):
    # Neither character nor ground truth used to generate these paths.
    if len(paths)!=len(truth):return None
    ar=np.array([sample_fraction(np.asarray(p),48) for p in paths])
    br=np.array([sample_fraction(np.asarray(p),48) for p in truth])
    f=np.linalg.norm(ar[:,None]-br[None],axis=-1).mean(-1)/64
    rev=np.linalg.norm(ar[:,None,::-1]-br[None],axis=-1).mean(-1)/64
    c=np.minimum(f,rev);i,j=linear_sum_assignment(c)
    return float(c[i,j].mean())
def exact_order_map(paths,char,archive='kanjivg.zip'):
    # Identical normalization, sample count, Hungarian assignment and direction
    # selection to order_trajectory(), not the dummy-penalty walk selector.
    target=dict_paths(archive,char)
    if len(paths)!=len(target):return None
    pp,_,_=normalize([np.asarray(x) for x in paths]);tt,_,_=normalize(target)
    n=len(pp);f=np.zeros((n,n));rev=np.zeros((n,n))
    for i,p in enumerate(pp):
        a=sample_fraction(p)
        for j,t in enumerate(tt):
            b=sample_fraction(t)
            f[i,j]=np.linalg.norm(a-b,axis=1).mean()
            rev[i,j]=np.linalg.norm(a[::-1]-b,axis=1).mean()
    ii,jj=linear_sum_assignment(np.minimum(f,rev))
    return {int(j):np.asarray(paths[i])[::-1] if rev[i,j]<f[i,j] else np.asarray(paths[i]) for i,j in zip(ii,jj)}
def ordered_error(h,rank,truth):
    if h is None or rank is None or len(h['paths_px'])!=len(truth):return None
    q=exact_order_map(h['paths_px'],rank['char'])
    if q is None or set(q)!=set(range(len(truth))):return None
    return float(np.mean([np.mean(np.linalg.norm(sample_fraction(q[i])-sample_fraction(truth[i]),axis=1))/64 for i in range(len(truth))]))
def rec(legacy,news,ch):
    if not legacy:return None
    h=legacy[0]
    return h if h['char']==ch else None
def measure(rows,weight):
    results=[]
    for r in rows:
        rank=fuse(r['base'],r['ink'],weight=weight,k=10)
        ch=rank[0]['char'];hs=r['hypotheses']
        rankwalk=walk_rank(hs,ch,'kanjivg.zip')
        q=rankwalk[0] if rankwalk else None
        hh=next((h for h in hs if q and h['id']==q['hypothesis']),None)
        order=ordered_error(hh,q,r['truth']) if hh and ch==r['char'] else None
        err=oracle_error(hh['paths_px'],r['truth']) if hh and ch==r['char'] else None
        results.append(dict(char=r['char'],stratum=r['stratum'],split=r['split'],width=r['width'],truth_count=r['stroke_count'],top=[a['char'] for a in rank],vector_top=[a['char'] for a in r['base'][:10]],ink_top=[a['char'] for a in r['ink'][:10]],selected=q,selected_count_match=bool(q and q['observed_paths']==r['stroke_count']),selected_unordered_error=err,selected_ordered_error=order,oracle_error=r['oracle_error'],oracle_count=r['oracle_count'],oracle_single_recall=r['oracle_single_recall'],base_count_match=r['base_count_match'],base_ordered_error=r['base_ordered_error'],v04_ms=r['v04_ms'],ink_ms=r['ink_ms']))
    return results
def summary(rows):
    n=len(rows);rr=rows
    def cnt(key,lim):return sum(r['char'] in r[key][:lim] for r in rr)
    def ok(key):return sum(r[key] is not None and r[key]<=.08 for r in rr)
    return dict(n=n,vector_top1=cnt('vector_top',1),vector_top10=cnt('vector_top',10),ink_top1=cnt('ink_top',1),ink_top10=cnt('ink_top',10),fused_top1=cnt('top',1),fused_top10=cnt('top',10),oracle_count=sum(r['oracle_count'] for r in rr),oracle_shape_008=ok('oracle_error'),single_truth=sum(r['truth_count']==1 for r in rr),single_candidate=sum(r['oracle_single_recall'] for r in rr),legacy_correct_count=sum(r['base_count_match'] for r in rr),legacy_correct_order_008=ok('base_ordered_error'),fused_correct_count=sum(r['char']==r['top'][0] and r['selected_count_match'] for r in rr),fused_correct_order_008=ok('selected_ordered_error'),median_v04_ms=float(np.median([r['v04_ms'] for r in rr])),median_ink_ms=float(np.median([r['ink_ms'] for r in rr])))
def main():
    idx=Index.build('kanjivg.zip','vector_index.npz');v04=RetraceIndex(CombinedIndex(idx));ink=InkIndex('kanjivg.zip',idx.chars,'ink_index.npz')
    data=parse_tdic('independent_data/all.tdic');sel=choose(data,idx.lookup);Path('independent_manifest.json').write_text(json.dumps(sel,ensure_ascii=False,indent=2))
    raw=[];fpath=Path('independent_raw.json')
    if fpath.exists():raw=json.loads(fpath.read_text())
    for r in sel[len(raw):]:
        m,truth,im=raster(data[r['char']],r['width'])
        # k=50 only enlarges reporting; v0.4 top1 is unchanged. Recompute legacy choice using exact k=10 per hypothesis.
        a=v04.query(m,k=50);b,dt=ink.query(m,100)
        hs=[h for h in a['hypotheses'] if 'paths_px' in h]
        errors=[oracle_error(h['paths_px'],truth) for h in hs];good=[e for e in errors if e is not None]
        ch=a['candidates'][0]['char'];legacy=[]
        for h in hs:
            for score in h['top'][:10]:
                if score['char']==ch:
                    n=len(set(idx.get(idx.lookup[ch],0)[:,5]));t,_=trajectory_score(score['score'],len(h['paths_px']),n)
                    legacy.append((t,h['id']))
        legacy.sort()
        bh=next((h for h in hs if legacy and h['id']==legacy[0][1]),None)
        # legacy used same fwd/rev Hungarian, so calculate with single fixed path rank.
        bq={'char':ch} if bh is not None and ch==r['char'] else None
        bo=ordered_error(bh,bq,truth) if bq else None
        raw.append(dict(**r,truth=[a.tolist() for a in truth],base=a['candidates'],ink=b,hypotheses=[dict(id=h['id'],paths_px=h['paths_px'],geometry_cost=h['geometry_cost'],retraces=h.get('retraces',[])) for h in hs],oracle_error=min(good) if good else None,oracle_count=bool(good),oracle_single_recall=(r['stroke_count']==1 and bool(good)),base_count_match=bool(bh and ch==r['char'] and len(bh['paths_px'])==r['stroke_count']),base_ordered_error=bo,v04_ms=sum(a['timing_ms'].values()),ink_ms=dt))
        print(len(raw),r['split'],r['char'],ch,b[0]['char'],r['stroke_count'],min(good) if good else None,flush=True)
        fpath.write_text(json.dumps(raw,ensure_ascii=False))
    dev=[r for r in raw if r['split']=='dev'];hold=[r for r in raw if r['split']=='holdout']
    scores=[]
    for w in [0.,.25,.5,.75,1.]:
        z=measure(dev,w);s=summary(z);scores.append(dict(weight=w,**s))
    selected=max(scores,key=lambda a:(a['fused_top1'],a['fused_top10'],-abs(a['weight']-.5)))['weight']
    assert selected==0.0  # frozen development choice, unchanged for holdout
    # freeze one chosen weight based only on development rows
    allrows=measure(raw,selected)
    report=dict(dataset='Tomoe data by Hiroyuki Komatsu, independent-source stroke dictionary; rasterised; no actual timing/pressure',source_commit='eb972ca751cc6c2dc6c7250a8ce29f08975876e4',n_total=len(raw),weight=selected,dev_weight_results=scores,dev=summary([r for r in allrows if r['split']=='dev']),holdout=summary([r for r in allrows if r['split']=='holdout']),rows=allrows)
    Path('independent_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
