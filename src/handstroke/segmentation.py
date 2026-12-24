"""Character boundary search using the actual recognition score, not stroke order.

The primitive projection intervals are evidence, not assumed characters.
Candidate groups use observed ink only; no line is joined or invented.
Alternative partitions remain diagnostic when image evidence is ambiguous.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .jpstroke import runs,bounding
from .glyph_budget import GlyphReview,review_result
@dataclass(frozen=True)
class SegmentationConfig:
    max_gap_ratio: float=.60
    max_width_ratio: float=1.55
    max_pieces: int=5
    character_prior: float=.04
    gap_penalty: float=.015
    keep: int=2

class VectorScoreAdapter:
    """Cache the unchanged recognizer, independent of dictionary-order recovery."""
    def __init__(self, recognizer):
        self.recognizer=recognizer
        self.cache={}
    @staticmethod
    def key(mask):
        mask=np.ascontiguousarray(mask,dtype=bool)
        return (mask.shape, np.packbits(mask,axis=None).tobytes())
    def query(self,mask):
        key=self.key(mask)
        if key not in self.cache:
            try:self.cache[key]=self.recognizer.query(mask,k=50)
            except GlyphReview as e:self.cache[key]=review_result(mask,e)
        return self.cache[key]
    def __call__(self,mask):
        r=self.query(mask)
        if r.get('status')=='review_budget':
            d=r['review'];raise GlyphReview(d['stage'],d['reason'],d['observed'],d['limit'],d['graph_stats'],d['work_counters'])
        if not r['candidates']:raise ValueError('no recognition candidates for segmentation group')
        c=r['candidates'][0]
        return float(c['score']),c['char']

def segment_scored(mask,scorer,orientation='horizontal',config=SegmentationConfig(),line_bounds=None):
    """Return best boxes and per-line ranked alternatives.

    Cost = piece_count × best recognition distance + character prior +
    relative internal white gaps. Multiplication by piece count avoids
    automatically preferring a single larger group solely because it has
    fewer terms. The prior is small on the original 0..1 score scale.
    Explicit user boxes should bypass this function.
    """
    if orientation not in ('horizontal','vertical'):raise ValueError('invalid orientation')
    if config.keep<1 or config.max_pieces<1:raise ValueError('invalid config')
    a=np.asarray(mask,bool) if orientation=='horizontal' else np.asarray(mask,bool).T
    lines=runs(a.any(1),max_gap=max(2,round(.012*min(a.shape)))) if line_bounds is None else list(line_bounds)
    if line_bounds is not None:
        cover=np.zeros(a.shape[0],bool);end=0
        for lo,hi in lines:
            if not (end<=lo<hi<=len(cover)):raise ValueError('invalid ordered line bounds')
            cover[lo:hi]=True;end=hi
        if np.any(a[~cover]):raise ValueError('line bounds discard observed ink')
    if orientation=='vertical':lines=list(reversed(lines))
    best=[];diagnostics=[]
    for l0,l1 in lines:
        h=l1-l0
        rr=runs(a[l0:l1].any(0),max_gap=max(1,round(.08*h)))
        n=len(rr)
        def box(i,j):
            u,v=rr[i][0],rr[j][1]
            return bounding(mask,(u,l0,v,l1) if orientation=='horizontal' else (l0,u,l1,v))
        dp=[[] for _ in range(n+1)];dp[0]=[(0,0.,(),())]
        groups=[]
        for i in range(n):
            if not dp[i]:continue
            for j in range(i,min(n,i+config.max_pieces)):
                if j>i and (rr[j][0]-rr[j-1][1]>h*config.max_gap_ratio or rr[j][1]-rr[i][0]>h*config.max_width_ratio):break
                b=box(i,j)
                if b is None:continue
                x,y,X,Y=b;m=mask[y:Y,x:X]
                try:sc,label=scorer(m);failure=None
                except GlyphReview as err:sc=label=None;failure=err.details
                if failure is not None:
                    # An unresolved singleton must remain in the partition.
                    # An unsafe merge is only a diagnostic alternative, never
                    # converted into a recognized character or guessed score.
                    mass=int(m.sum())
                    groups.append(dict(start=i,stop=j+1,bbox_px=b,label=None,recognition_score=None,
                                       cost=None,status='review_budget',review=failure,review_ink_pixels=mass))
                    if j>i:continue
                    cost=0. # no score exists; primary objective is review ink.
                else:
                    if not np.isfinite(sc) or sc<0:raise ValueError('recognizer returned invalid score')
                    gaps=sum((rr[k][0]-rr[k-1][1])/max(1,h) for k in range(i+1,j+1))
                    cost=(j-i+1)*float(sc)+config.character_prior+config.gap_penalty*gaps
                    mass=0
                    groups.append(dict(start=i,stop=j+1,bbox_px=b,label=label,recognition_score=float(sc),cost=cost))
                for reviewed,total,bb,labels in dp[i]:
                    dp[j+1].append((reviewed+mass,total+cost,bb+(b,),labels+(label,)))
                dp[j+1].sort(key=lambda k:(k[0],k[1],k[2],tuple(v or '' for v in k[3])))
                dp[j+1]=dp[j+1][:config.keep]
        if not dp[n]:raise ValueError('no valid segmentation; use explicit boxes')
        choices=[dict(cost=float(c),boxes=list(b),labels=list(labels),review_ink_pixels=int(rev)) for rev,c,b,labels in dp[n]]
        best.extend(choices[0]['boxes'])
        diagnostics.append(dict(line_bounds=[l0,l1],primitive_intervals=rr,projection_baseline=[box(i,i) for i in range(n)],groups=groups,alternatives=choices,score_gap=choices[1]['cost']-choices[0]['cost'] if len(choices)>1 and choices[0]['review_ink_pixels']==choices[1]['review_ink_pixels'] else None))
    return best,diagnostics
