#!/usr/bin/env python3
"""JPStroke v0.3: scored split/continue alternatives at skeleton junctions.
All path joins follow original skeleton pixels. 60 degree geometric vector
splitting is separate from path-continuation hypotheses.
"""
from dataclasses import dataclass
from collections import deque
from itertools import product
import argparse,json,time,math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from .vector_match import *
from .combined_compare import CombinedIndex,separate
from .flexible_match import points,soft_match

@dataclass
class Arc:
    nodes:list
    junctions:tuple

class JunctionGraph:
    def __init__(self,mask):
        self.mask=thin(np.pad(mask,2));self.p,r,c,_,degree=graph(self.mask)
        self.adj=[[] for _ in self.p]
        for a,b in zip(r,c):self.adj[a].append(int(b))
        # Connected degree>=3 pixel cores: avoid artificial multiple junctions
        # in a tiny connected crossing patch. Do not collapse separate junctions.
        core=set(np.flatnonzero(degree>=3).tolist());self.cores=[];self.core_of={}
        while core:
            start=min(core);core.remove(start);nodes=[start];q=deque([start])
            while q:
                a=q.popleft()
                for b in self.adj[a]:
                    if b in core:core.remove(b);nodes.append(b);q.append(b)
            i=len(self.cores);self.cores.append(set(nodes))
            for a in nodes:self.core_of[a]=i
        used=set();self.arcs=[];self.dots=[];self.internal=set()
        def key(a,b):return tuple(sorted((a,b)))
        for a,j in self.core_of.items():
            for b in self.adj[a]:
                if self.core_of.get(b,-1)==j:self.internal.add(key(a,b))
        used.update(self.internal)
        def trace(a,b):
            ids=[a,b];used.add(key(a,b))
            while b not in self.core_of and len(self.adj[b])==2:
                n=next(x for x in self.adj[b] if x!=a)
                if key(b,n) in used:break
                ids.append(n);used.add(key(b,n));a,b=b,n
            self.arcs.append(Arc(ids,(self.core_of.get(ids[0],-1),self.core_of.get(ids[-1],-1))))
        # First trace every core port and non-degree-2 terminal.
        for a in range(len(self.p)):
            if not self.adj[a]:self.dots.append([a])
            if a in self.core_of or len(self.adj[a])!=2:
                for b in sorted(self.adj[a]):
                    if key(a,b) not in used:trace(a,b)
        for a in range(len(self.p)):
            for b in sorted(self.adj[a]):
                if key(a,b) not in used:trace(a,b)
        self.all_edges={key(a,b) for a,ls in enumerate(self.adj) for b in ls}
        assert used==self.all_edges
        self.ports=[[] for _ in self.cores]
        for i,a in enumerate(self.arcs):
            for end,j in enumerate(a.junctions):
                if j>=0:self.ports[j].append(2*i+end)
        self.span=max(float(np.ptp(self.p,axis=0).max()),1.) if len(self.p) else 1.
        self.routes={}
        # All non-core arcs retained (including short ones); no hiding ink.
        self.branch_edges=self.all_edges-self.internal
    def port_nodes(self,port):
        arc=self.arcs[port//2].nodes
        return arc if port%2==0 else arc[::-1]
    def tangent(self,port):
        ids=self.port_nodes(port);p=self.p[ids]
        # Direction outward from core, using an arc-length window up to ~5 pixels.
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        target=max(5.,min(12.,.14*self.span))
        i=min(len(p)-1,max(1,int(np.searchsorted(dist,target))))
        # Ignore the first few digitized core-adjacent pixels if the arc
        # is long enough; the crossing can displace the local centerline.
        start=min(i-1,int(np.searchsorted(dist,min(4.,.45*dist[i])))) if i>=4 else 0
        v=p[i]-p[start]
        return v/max(float(np.linalg.norm(v)),1e-9)
    def route(self,a,b):
        x=self.port_nodes(a)[0];y=self.port_nodes(b)[0]
        if (x,y) in self.routes:return self.routes[x,y]
        if x==y:return [x]
        j=self.core_of[x];assert self.core_of[y]==j
        q=deque([x]);prev={x:None}
        while q and y not in prev:
            k=q.popleft()
            for z in self.adj[k]:
                if z in self.cores[j] and z not in prev:prev[z]=k;q.append(z)
        assert y in prev
        path=[y]
        while path[-1]!=x:path.append(prev[path[-1]])
        path=path[::-1];self.routes[x,y]=path;self.routes[y,x]=path[::-1]
        return path
    def pair_info(self,a,b):
        # outward tangents opposite => zero turn when traversing crossing.
        u,v=self.tangent(a),self.tangent(b)
        turn=float(np.degrees(np.arccos(np.clip(-u@v,-1,1))))
        route=self.route(a,b)
        return dict(ports=[a,b],turn_deg=turn,core_route_px=float(np.linalg.norm(np.diff(self.p[route],axis=0),axis=1).sum()) if len(route)>1 else 0.)
    def local(self,j,cap=128):
        ports=tuple(sorted(self.ports[j]));n=len(ports)
        # All partial matchings for <=8 ports. For larger clusters, prune
        # intermediate states to a fixed bound. Each port used at most once.
        info={(a,b):self.pair_info(a,b) for k,a in enumerate(ports) for b in ports[k+1:]}
        def pair_cost(a,b):
            t=info[tuple(sorted((a,b)))]
            return (t['turn_deg']/90.)**1.45 + .06*t['core_route_px']/max(1.,self.span*.05)
        states=[(0.,ports,(),())];done=[];exact=n<=8
        while states:
            new=[]
            for cost,left,pairs,splits in states:
                if not left:done.append((cost,pairs,splits));continue
                a,*rest=left
                new.append((cost+.44,tuple(rest),pairs,splits+(a,)))
                for b in rest:
                    new.append((cost+pair_cost(a,b),tuple(x for x in rest if x!=b),pairs+((a,b),),splits))
            states=new if exact else sorted(new,key=lambda s:(s[0],s[2],s[3]))[:cap]
        # Guarantee explicitly split-all for high degree, even if beam pruned.
        if not any(not pairs for _,pairs,_ in done):done.append((.44*n,(),ports))
        done.sort(key=lambda s:(s[0],s[1],s[2]))
        options=[]
        for i,(cost,pairs,splits) in enumerate(done):
            options.append(dict(id=i,cost=float(cost/max(1,n)),pairs=[info[tuple(sorted(p))] for p in pairs],split_ports=list(splits),kind='all_split' if not pairs else ('fully_connected' if not splits else 'partial')))
        return dict(junction=j,xy_px=self.p[list(self.cores[j])].mean(0).tolist(),ports=list(ports),exact_enumeration=exact,options=options)
    def assemble(self,locals_,choices):
        links={}
        for j,o in enumerate(choices):
            for pair in locals_[j]['options'][o]['pairs']:
                a,b=pair['ports'];assert a not in links and b not in links;links[a]=b;links[b]=a
        seen=set();paths=[];arc_ids=[]
        def traverse(start):
            port=start;path=[];ids=[]
            while port//2 not in seen:
                i=port//2;seen.add(i);ids.append(i)
                a=self.port_nodes(port)
                if path:
                    assert path[-1]==a[0];path+=a[1:]
                else:path+=a
                out=port^1
                if out not in links:break
                nxt=links[out];path+=self.route(out,nxt)[1:]
                if nxt//2 in seen:break
                port=nxt
            return path,ids
        # first open paths, then cycles.
        for port in range(2*len(self.arcs)):
            if port not in links and port//2 not in seen:
                pa,ids=traverse(port);paths.append(pa);arc_ids.append(ids)
        for port in range(2*len(self.arcs)):
            if port//2 not in seen:
                pa,ids=traverse(port);paths.append(pa);arc_ids.append(ids)
        paths+=self.dots;arc_ids += [[] for _ in self.dots]
        # Isolated core cluster with no ports: preserve as a core dot, not invented ink.
        for j,pp in enumerate(self.ports):
            if not pp:paths.append([min(self.cores[j])]);arc_ids.append([])
        assert len(seen)==len(self.arcs)
        covered=[];used_edges=set()
        for k,pa in enumerate(paths):
            for a,b in zip(pa,pa[1:]):
                e=tuple(sorted((a,b)));assert e in self.all_edges;used_edges.add(e)
                if e in self.branch_edges:covered.append(e)
        assert len(covered)==len(set(covered)) and set(covered)==self.branch_edges
        arrays=[self.p[pa] for pa in paths if pa]
        return arrays,arc_ids,dict(branch_edges=len(covered),all_branch_edges=len(self.branch_edges),core_edges_covered=len(self.internal&used_edges),core_edges_total=len(self.internal))
    def candidates(self,budget=12):
        local=[self.local(j) for j in range(len(self.cores))]
        if not local:
            pa,ids,cov=self.assemble([],[])
            return [dict(id='j0',choices=[],geometry_cost=0.,paths=pa,arc_ids=ids,coverage=cov)],local
        # beam + explicit all-split + best one-junction perturbations
        # Include candidate diversity, not just globally near-identical full joins.
        beam=[(0.,())];J=len(local)
        for l in local:
            beam=sorted([(s+o['cost']/J,seq+(o['id'],)) for s,seq in beam for o in l['options']],key=lambda x:(x[0],x[1]))[:budget]
        best=beam[0][1];all_split=tuple(next(o['id'] for o in l['options'] if o['kind']=='all_split') for l in local)
        def cost(seq):return sum(l['options'][i]['cost'] for l,i in zip(local,seq))/J
        selected=[best]
        if all_split!=best:selected.append(all_split)
        # Single junction: retain every enumerated case within budget.
        if J==1:
            selected+= [s for _,s in beam if s not in selected]
        else:
            # Ensure best alternative at multiple distinct junctions before filling.
            alternatives=[]
            for j,l in enumerate(local):
                for o in l['options'][1:]:
                    s=list(best);s[j]=o['id'];s=tuple(s)
                    if s!=all_split:alternatives.append((cost(s),j,s))
            first={}
            for s,j,seq in sorted(alternatives):
                if j not in first:first[j]=(s,seq)
            # Include a few genuinely different branch partners, not only
            # deleting a straight connection. Choose least-cost such change at
            # each junction, then rotate coverage across different junctions.
            partner_changes=[]
            for j,l in enumerate(local):
                bp={tuple(p['ports']) for p in l['options'][best[j]]['pairs']}
                for o in l['options']:
                    if not ({tuple(p['ports']) for p in o['pairs']}-bp):continue
                    seq=list(best);seq[j]=o['id'];seq=tuple(seq)
                    partner_changes.append((cost(seq),j,seq));break
            for _,_,seq in sorted(partner_changes)[:max(1,budget//3)]:
                if len(selected)>=budget:break
                if seq not in selected:selected.append(seq)
            for _,seq in sorted(first.values()):
                if len(selected)>=min(budget,max(3,2*budget//3)):break
                if seq not in selected:selected.append(seq)
            for _,seq in beam:
                if len(selected)>=budget:break
                if seq not in selected:selected.append(seq)
            for _,_,seq in sorted(alternatives):
                if len(selected)>=budget:break
                if seq not in selected:selected.append(seq)
        out=[]
        for i,seq in enumerate(selected[:budget]):
            paths,arc_ids,cov=self.assemble(local,seq)
            out.append(dict(id=f'j{i}',choices=list(seq),geometry_cost=cost(seq),paths=paths,arc_ids=arc_ids,coverage=cov))
        return out,local

def labeled_points(v):
    n=np.maximum(1,np.ceil(np.maximum(v[:,4],np.linalg.norm(v[:,2:4],axis=1))/.055).astype(int))
    ids=np.repeat(np.arange(len(v)),n)
    # flexible_match.points uses same spacing and geometry
    p,w=points(v);assert len(p)==len(ids)
    return p,w,v[ids,5].astype(np.int32)

def group_cost(a,b,dist):
    # Many-to-many geometry may be identical after 60° split. Soft grouping
    # consistency distinguishes continuous path hypotheses without imposing stroke order.
    pa,wa,ga=a;pb,wb,gb=b
    def penalty(g,h,w,i):
        match=h[i]
        _,g=np.unique(g,return_inverse=True);_,match=np.unique(match,return_inverse=True)
        cols=int(match.max())+1
        mat=np.bincount(g*cols+match,weights=w,minlength=(int(g.max())+1)*cols).reshape(-1,cols)
        return float(1-mat.max(axis=1).sum())
    return float(np.clip(.5*(penalty(ga,gb,wa,dist.argmin(1))+penalty(gb,ga,wb,dist.argmin(0))),0,1))

class HypothesisIndex:
    def __init__(self,combined):
        self.combined=combined;self.idx=combined.idx;self.cache={}
    def query(self,mask,budget=12,shortlist=128,per_hypothesis=40,k=10):
        t=time.perf_counter();g=JunctionGraph(mask);hs,local=g.candidates(budget)
        # Exact v0.2 baseline as fallback. Denote independent baseline topology.
        base=image_vectors(mask);vlist=[base]+[vectors(h['paths']) for h in hs]
        ids=['v02']+[h['id'] for h in hs];costs=[0.]+[h['geometry_cost'] for h in hs]
        f=np.stack([embedding(v) for v in vlist]);a=np.stack([embedding(separate(v)) for v in vlist])
        t1=time.perf_counter()
        sim=(.6*(f@self.idx.features.T)+.4*(a@self.combined.features.T)).reshape(len(vlist),-1,2)
        bests=sim.max(2);t2=time.perf_counter()
        # For every candidate use own shortlist, not baseline mask of letters.
        # Keep exact v0.2 shortlist and add new hypothesis candidate sets.
        ranks=[];byscore={};base_scores=[];union=set()
        ppts=[labeled_points(v) for v in vlist]
        for h,(v,pa,geo) in enumerate(zip(vlist,ppts,costs)):
            n=min(shortlist if h==0 else per_hypothesis,len(self.idx.chars))
            cand=np.argpartition(-bests[h],n-1)[:n]
            union.update(map(int,cand));scores=[]
            for i in cand:
                variants=[]
                for j in (0,1):
                    key=(int(i),j)
                    if key not in self.cache:self.cache[key]=labeled_points(self.idx.get(i,j))
                    pb=self.cache[key];d=cdist(pa[0],pb[0])
                    fine=.5*(pa[1]@d.min(1)+pb[1]@d.min(0))
                    geom=.75*(1-float(sim[h,i,j]))+.25*min(fine/.35,1.)
                    grouping=group_cost(pa,pb,d)
                    # A small grouping prior, because ink cannot prove pen strokes.
                    total=geom + .025*grouping + .025*geo
                    variants.append((total,geom,grouping,j))
                total,geom,grp,j=min(variants)
                rec=dict(char=self.idx.chars[i],score=float(total),dictionary_score=float(geom),grouping_cost=float(grp),geometry_cost=float(geo),variant=int(j),hypothesis=ids[h])
                scores.append(rec)
                if rec['char'] not in byscore or total<byscore[rec['char']]['score']:byscore[rec['char']]=rec
            scores.sort(key=lambda d:(d['score'],d['char']))
            ranks.append(dict(id=ids[h],geometry_cost=float(geo),vectors=v.tolist(),top=scores[:k],dictionary_candidates=len(cand)))
        result=sorted(byscore.values(),key=lambda d:(d['score'],d['char']))[:k]
        for h,r in zip(hs,ranks[1:]):
            r.update(choices=h['choices'],paths_px=[p.tolist() for p in h['paths']],path_arc_ids=h['arc_ids'],coverage=h['coverage'])
        # Every local option carries geometric score; if a whole-word
        # hypothesis instantiated it, also attach best observed dictionary score.
        for j,l in enumerate(local):
            for o in l['options']:
                evaluated=[h for h in ranks[1:] if h['choices'][j]==o['id']]
                winner=min(evaluated,key=lambda h:h['top'][0]['score']) if evaluated else None
                o['evaluated_global_count']=len(evaluated)
                o['best_global']=dict(hypothesis=winner['id'],**{k:winner['top'][0][k] for k in ('char','score','dictionary_score','grouping_cost')}) if winner else None
        ranked_hypotheses=[dict(id=h['id'],choices=h.get('choices'),geometry_cost=h['geometry_cost'],best=h['top'][0]) for h in sorted(ranks,key=lambda h:(h['top'][0]['score'],h['id']))]
        return dict(candidates=result,hypotheses=ranks,ranked_hypotheses=ranked_hypotheses,junctions=local,union_size=len(union),union_chars=[self.idx.chars[i] for i in sorted(union)],timing_ms=dict(graph_vectors=(t1-t)*1000,coarse=(t2-t1)*1000,rerank=(time.perf_counter()-t2)*1000))
def main():
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--boxes');p.add_argument('--archive',default='kanjivg.zip');p.add_argument('--index',default='vector_index.npz');p.add_argument('--aspect',default='aspect_features.npz');p.add_argument('--output',default='junction_result.json');p.add_argument('--budget',type=int,default=12);p.add_argument('--per-hypothesis',type=int,default=40);p.add_argument('--shortlist',type=int,default=128);p.add_argument('--top',type=int,default=10)
    a=p.parse_args();
    if a.budget<2 or a.per_hypothesis<1 or a.shortlist<1 or a.top<1:p.error('budget >=2; shortlist, per-hypothesis and top >=1')
    idx=Index.build(a.archive,a.index);query=HypothesisIndex(CombinedIndex(idx,a.aspect));im,mask,_=read_mask(a.image)
    boxes=json.load(open(a.boxes)) if a.boxes else None
    results=[]
    for box in segment(mask,boxes=boxes):
        x,y,X,Y=box;r=query.query(mask[y:Y,x:X],a.budget,shortlist=a.shortlist,per_hypothesis=a.per_hypothesis,k=a.top)
        r['bbox_px']=box;r['path_px_to_image_offset']=[x-2,y-2];results.append(r)
    Path(a.output).write_text(json.dumps({'version':'0.3','glyphs':results},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
