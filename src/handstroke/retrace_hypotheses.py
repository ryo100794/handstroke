#!/usr/bin/env python3
"""JPStroke v0.4: bounded reversible stroke walks on the original skeleton.
A repeated edge is a possible pen retrace, never new observed ink. All v0.3
hypotheses remain available and all original external edges remain covered.
"""
from .junction_hypotheses import *
from collections import Counter
from scipy.optimize import linear_sum_assignment
from .jpstroke import stroke_points,load_templates
from scipy.spatial import cKDTree
from .glyph_budget import WorkBudget,DEFAULT_GLYPH_LIMITS,GlyphReview,review_result,coverage_report,attach_source_coordinates

def edgekey(a,b):return tuple(sorted((a,b)))

def core_path(g,a,b):
    if a==b:return [a]
    if a not in g.core_of or g.core_of.get(a)!=g.core_of.get(b):return None
    j=g.core_of[a]; prev={a:None};q=deque([a])
    while q and b not in prev:
        k=q.popleft()
        for z in sorted(g.adj[k]):
            if z in g.cores[j] and z not in prev:prev[z]=k;q.append(z)
    if b not in prev:return None
    out=[b]
    while out[-1]!=a:out.append(prev[out[-1]])
    return out[::-1]

def edge_lengths(g):
    if not hasattr(g,'_walk_lengths'):
        g._walk_lengths={e:float(np.linalg.norm(g.p[e[0]]-g.p[e[1]])) for e in g.all_edges}
    return g._walk_lengths

def walk_len(g,ids):
    lens=edge_lengths(g)
    return sum(lens[edgekey(a,b)] for a,b in zip(ids,ids[1:]))

def paths_to_nodes(g,paths):
    point_to_node={tuple(p):i for i,p in enumerate(g.p)}
    return [[point_to_node[tuple(p)] for p in path] for path in paths]

def canonical_walk(paths):
    return tuple(sorted(min(tuple(p),tuple(p[::-1])) for p in paths))

def coverage(g,paths):
    cnt=Counter(edgekey(a,b) for p in paths for a,b in zip(p,p[1:]))
    assert set(cnt)<=g.all_edges
    assert set(cnt)>=g.branch_edges
    repeated={e:n-1 for e,n in cnt.items() if n>1}
    return dict(branch_edges=len(g.branch_edges&set(cnt)),all_branch_edges=len(g.branch_edges),
                core_edges_covered=len(g.internal&set(cnt)),core_edges_total=len(g.internal),
                repeated_external_edges=sum(n for e,n in repeated.items() if e in g.branch_edges),
                repeated_core_edges=sum(n for e,n in repeated.items() if e in g.internal),
                traversal_length_px=sum(edge_lengths(g)[e]*n for e,n in cnt.items()),
                unique_ink_length_px=sum(edge_lengths(g)[e] for e in cnt),
                max_edge_visits=max(cnt.values(),default=0))

def expansions(g,paths,groups,history,max_ratio=.5,work=None):
    # Attach an entire existing path to one junction along another path.
    # A branch whose other end is closed returns by reversal. A closed loop
    # traverses once if its two endpoints lie in the same core.
    # An unrelated component or physical gap is never bridged.
    prev_cost=coverage(g,paths);unique=max(prev_cost['unique_ink_length_px'],1.)
    out=[]
    # Index eligible endpoints once. The iteration order remains old j,rev
    # order for every main; index only skips pairs for which old spots=[].
    eligible_by_core={}
    for j,other in enumerate(paths):
        if len(other)<2:continue
        for rev in (False,True):
            branch=other[::-1] if rev else other
            start,end=branch[0],branch[-1];core=g.core_of.get(start)
            if core is None:continue
            closed=(g.core_of.get(end)==core)
            if not closed and len(g.adj[end])!=1:continue
            eligible_by_core.setdefault(core,[]).append((j,rev,branch,start,end,core,closed))
    total_nodes=sum(map(len,paths))
    for i,main in enumerate(paths):
        if len(main)<3:continue
        by_core={}
        for k in range(1,len(main)-1):
            core=g.core_of.get(main[k])
            if core is not None:by_core.setdefault(core,[]).append(k)
        if not by_core:continue
        eligible=sorted((q for core in by_core for q in eligible_by_core.get(core,())),key=lambda q:(q[0],q[1]))
        for j,rev,branch,start,end,core,closed in eligible:
            if i==j:continue
            spots=by_core[core]
            for k in spots:
                if work is not None:
                    work.tick('retrace_expansion','retrace_anchor_attempts')
                    # Charge an entire traversal before candidate construction
                    # and repeated coverage/length/canonical computations.
                    work.tick('retrace_expansion','retrace_node_work',4*(total_nodes+2*len(branch)))
                conn=core_path(g,main[k],start)
                if conn is None:continue
                if closed:
                    ret=core_path(g,end,main[k])
                    if ret is None:continue
                    detour=conn+branch[1:]+ret[1:]
                else:
                    leg=conn+branch[1:];detour=leg+leg[-2::-1]
                if len(detour)<3:continue
                added=walk_len(g,detour)-walk_len(g,branch)
                if added>max_ratio*unique+1e-9:continue
                if work is not None:
                    work.tick('retrace_expansion','retrace_materialized_nodes',total_nodes+len(detour))
                combined=main[:k]+detour+main[k+1:]
                newpaths=[p for n,p in enumerate(paths) if n!=j]
                ii=i-(j<i);newpaths[ii]=combined
                newgroups=[p[:] for n,p in enumerate(groups) if n!=j]
                newgroups[ii]=sorted(groups[i]+groups[j])
                cov=coverage(g,newpaths)
                if cov['max_edge_visits']>3 or cov['traversal_length_px']-cov['unique_ink_length_px']>.8*unique:continue
                ratio=max(0.,added)/unique
                # Topology choice is a prior, not evidence of actual pen lifting.
                # Small detours preferred; allow alternate penalty comparisons.
                rec=dict(junction=int(core),main_path_original_groups=groups[i],branch_original_groups=groups[j],
                         anchor_px=g.p[main[k]].tolist(),branch_start_px=g.p[start].tolist(),branch_end_px=g.p[end].tolist(),
                         kind='closed_loop' if closed else 'out_and_back',
                         added_traversal_px=added,extra_fraction=ratio)
                if work is not None:work.tick('retrace_expansion','retrace_generated')
                out.append((newpaths,newgroups,history+[rec],.08+.35*ratio))
    return out

class RetraceGraph(JunctionGraph):
    def candidates(self,budget=12,retrace_budget=8,max_detours=2,work=None):
        t0=time.perf_counter();orig,local=super().candidates(budget)
        t1=time.perf_counter();self.candidate_timing_ms={'base_junction':(t1-t0)*1000,'retrace_expansion':0.}
        if retrace_budget<=0:return orig,local
        pool=[];known={canonical_walk(paths_to_nodes(self,h['paths'])) for h in orig}
        for h in orig:
            initial=paths_to_nodes(self,h['paths']);groups=[[i] for i in range(len(initial))]
            # A hypothesis can re-use the geometrical support of its unique
            # branches while traversing it more than once. Only the grouping
            # changes for dictionary comparison, so retrace never double counts ink.
            v=vectors(h['paths'])
            frontier=[(initial,groups,[],0.)]
            for step in range(max_detours):
                nxt=[]
                for paths,groups,hist,prior in frontier:
                    for pp,gg,hh,extra in expansions(self,paths,groups,hist,work=work):
                        key=canonical_walk(pp)
                        if key in known:continue
                        known.add(key);pen=prior+extra
                        cov=coverage(self,pp)
                        vv=v.copy()
                        for k,gr in enumerate(gg):
                            vv[np.isin(v[:,5],gr),5]=k
                        arcs=[sorted({a for source in gr for a in h['arc_ids'][source]}) for gr in gg]
                        r=dict(choices=h['choices'],geometry_cost=h['geometry_cost']+pen,paths=[self.p[p] for p in pp],
                            arc_ids=arcs,coverage=cov,base_hypothesis=h['id'],retraces=hh,ink_vectors=vv,
                            retrace_prior=pen,source_group_map=gg,traversal_ids=pp)
                        pool.append(r);nxt.append((pp,gg,hh,pen))
                # Bound generation for higher-complexity glyphs.
                frontier=sorted(nxt,key=lambda z:(round(z[-1],12),len(z[0]),canonical_walk(z[0])))[:6]
                if not frontier:break
        pool.sort(key=lambda r:(round(r['geometry_cost'],12),len(r['paths']),len(r['retraces']),canonical_walk(r['traversal_ids'])))
        # Up to half of budget is cheapest per different base/anchor, the rest
        # ordered globally; retain exactly the baseline candidates as fallback.
        chosen=[];keys=set()
        for r in pool:
            d=r['retraces'][0]
            key=(d['junction'],tuple(d['branch_original_groups']),r['base_hypothesis'],len(r['retraces']))
            if key in keys:continue
            keys.add(key);chosen.append(r)
            if len(chosen)>=max(1,retrace_budget//2):break
        for r in pool:
            if len(chosen)>=retrace_budget:break
            if any(r is c for c in chosen):continue
            chosen.append(r)
        for i,r in enumerate(chosen):
            r['id']=f'r{i}';r['enumerated_before_budget']=len(pool)
        self.candidate_timing_ms["retrace_expansion"]=(time.perf_counter()-t1)*1000
        return orig+chosen,local

def traversal_vectors(paths):
    # Directional, ordered vectors for export only; unlike dictionary search
    # they retain repeated strokes and pen-down path order.
    pp,lo,scale=normalize(paths)
    data=[]
    for i,p in enumerate(pp):
        for seq,q in enumerate(split_turns(p)):
            a=q[0];b=q[-1]
            data.append(dict(path_id=i,segment_index=seq,start_norm=a.tolist(),delta_norm=(b-a).tolist(),
                             traversal_length_norm=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())))
    return dict(origin_px=lo.tolist(),scale_px=scale,segments=data)

def trajectory_score(score,observed_paths,dictionary_strokes,weight=.015):
    # This count prior selects a trajectory for a fixed candidate character.
    # It never changes character recognition rankings.
    diff=abs(observed_paths-dictionary_strokes)/max(observed_paths,dictionary_strokes,1)
    return float(score+weight*diff),float(diff)

def sample_fraction(p,n=48):
    p=np.asarray(p,float)
    if len(p)==1:return np.repeat(p,n,axis=0)
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    keep=np.r_[True,np.diff(s)>1e-9];p=p[keep];s=s[keep]
    if s[-1]==0:return np.repeat(p[:1],n,axis=0)
    x=np.linspace(0,s[-1],n)
    return np.column_stack([np.interp(x,s,p[:,i]) for i in range(2)])

def order_trajectory(g,paths,char,archive,offset=(0,0),vmax=140.):
    """Match continuous path hypotheses to dictionary stroke order when counts agree.
    Preserve both directions in the score table. Do not assert historical order.
    """
    target=load_templates(archive,char)[char]
    edt=ndi.distance_transform_edt(np.pad(g.input_mask,2));p_ref=max(1.,np.percentile(2*edt[g.mask],95))
    tree=cKDTree(g.p[list(g.core_of)]) if g.core_of else None
    def estimate(q,start):
        pts,_=stroke_points([np.arange(len(q))],q,edt,offset,1.,p_ref,vmax,start_time=start,junction_tree=tree)
        pts=pts[0]
        # An abrupt 180-degree reversal cannot have maximum physical speed.
        # This is a synthetic acceleration prior, not an observed velocity.
        speed=np.asarray([v['speed_px_s_est'] for v in pts],float)
        if len(q)>=3:
            u=q[1:-1]-q[:-2];v=q[2:]-q[1:-1]
            co=np.sum(u*v,axis=1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-9)
            turns=np.flatnonzero(co<-.85)+1
            for k in turns:
                for j in range(max(0,k-2),min(len(q),k+3)):
                    speed[j]=min(speed[j],vmax*(.12+.44*abs(j-k)))
        dt=np.linalg.norm(np.diff(q,axis=0),axis=1)/np.maximum((speed[:-1]+speed[1:])/2,1e-6)
        times=start+np.r_[0,np.cumsum(dt)]
        for j,v in enumerate(pts):v['speed_px_s_est']=round(float(speed[j]),4);v['time_s_est']=round(float(times[j]),6)
        return pts,float(times[-1])
    if len(paths)!=len(target):
        return dict(status='review_stroke_count',observed_paths=len(paths),dictionary_strokes=len(target),estimated_only=True,
                    unordered_paths=[dict(source_path=i,points=estimate(q,0.)[0]) for i,q in enumerate(paths)])
    pp,_,_=normalize(paths);tt,_,_=normalize(target)
    n=len(pp);cost=np.zeros((n,n));rev=np.zeros((n,n),bool);allcost=[]
    for i,a in enumerate(pp):
        row=[]
        for j,b in enumerate(tt):
            ar=sample_fraction(a);br=sample_fraction(b)
            f=float(np.mean(np.linalg.norm(ar-br,axis=1)))
            r=float(np.mean(np.linalg.norm(ar[::-1]-br,axis=1)))
            cost[i,j]=min(f,r);rev[i,j]=r<f;row.append([f,r])
        allcost.append(row)
    ii,jj=linear_sum_assignment(cost)
    which={int(j):int(i) for i,j in zip(ii,jj)};edt=ndi.distance_transform_edt(np.pad(g.input_mask,2));p_ref=max(1.,np.percentile(2*edt[g.mask],95))
    tree=cKDTree(g.p[list(g.core_of)]) if g.core_of else None
    t=0.;strokes=[]
    for j in range(n):
        i=which[j];q=paths[i][::-1] if rev[i,j] else paths[i]
        pts,t=estimate(q,t)
        # stroke_points uses one speed envelope across continuous retread
        # path. Its pressure estimates are not independent measurements for
        # overlapping ink.
        strokes.append(dict(stroke_index=j+1,source_path=i,reversed=bool(rev[i,j]),shape_residual=float(cost[i,j]),points=pts));t+=.08
    return dict(status='provisional_dictionary_order',ordered_vectors=traversal_vectors([paths[which[j]][::-1] if rev[which[j],j] else paths[which[j]] for j in range(n)]),mean_normalized_residual=float(cost[ii,jj].mean()),direction_costs=allcost,estimated_only=True,strokes=strokes)

class RetraceIndex:
    def __init__(self,combined,limits=DEFAULT_GLYPH_LIMITS,scoring="legacy",retrieval="legacy",geometry_index=None):
        from .spatial_geometry import PROFILES
        if scoring not in PROFILES: raise ValueError(f"unknown scoring profile {scoring}")
        self.combined=combined;self.idx=combined.idx;self.cache={};self.limits=limits;self.scoring=scoring;self.shape_cache={};self.shape_cache_bytes=0
        if retrieval not in ("legacy","expanded","relational","diverse"):raise ValueError("unknown retrieval profile")
        self.retrieval=retrieval
        if retrieval in ("relational","diverse"):
            from .coarse_geometry import GeometryIndex
            self.coarse_index=GeometryIndex(self.idx,geometry_index)
    def query(self,mask,budget=12,shortlist=128,per_hypothesis=40,k=10,retrace_budget=8):
        t=time.perf_counter();work=WorkBudget(self.limits)
        if self.retrieval in ("expanded","diverse"):shortlist*=2;per_hypothesis*=2
        work.preflight(mask)
        work.check('configuration','hypotheses',budget+retrace_budget+1)
        work.check('configuration','shortlist',shortlist)
        work.check('configuration','per_hypothesis',per_hypothesis)
        work.check('configuration','returned_k',k)
        g=RetraceGraph(mask);g.input_mask=mask;work.graph(g);tg=time.perf_counter()
        hs,local=g.candidates(budget,retrace_budget,work=work);tc=time.perf_counter()
        # Exact v0.2 baseline as fallback. Denote independent baseline topology.
        base=image_vectors(mask);vlist=[base]+[h['ink_vectors'] if 'ink_vectors' in h else vectors(h['paths']) for h in hs]
        ids=['v02']+[h['id'] for h in hs];costs=[0.]+[h['geometry_cost'] for h in hs]
        for v in vlist:
            npts=int(np.maximum(1,np.ceil(np.maximum(v[:,4],np.linalg.norm(v[:,2:4],axis=1))/.055).astype(int)).sum())
            work.check('vectorization','query_sample_points',npts)
            work.tick('vectorization','total_query_sample_points',npts)
        f=np.stack([embedding(v) for v in vlist]);a=np.stack([embedding(separate(v)) for v in vlist])
        t1=time.perf_counter()
        sim=(.6*(f@self.idx.features.T)+.4*(a@self.combined.features.T)).reshape(len(vlist),-1,2)
        retrieval_sim=sim
        if self.retrieval in ("relational","diverse"):
            for v in vlist:
                work.check("coarse_geometry","geometry_vectors",len(v))
                work.tick("coarse_geometry","geometry_assignment_cube",len(v)**3)
                work.tick("coarse_geometry","geometry_pair_cells",len(v)**2)
            A,R=self.coarse_index.components(vlist)
            retrieval_sim=.60*sim+.25*A+.15*R
        bests=retrieval_sim.max(2);t2=time.perf_counter()
        # For every candidate use own shortlist, not baseline mask of letters.
        # Keep exact v0.2 shortlist and add new hypothesis candidate sets.
        ranks=[];byscore={};base_scores=[];union=set()
        ppts=[labeled_points(v) for v in vlist]
        from .spatial_geometry import PROFILES,prepare,compare,coalesce,isolated_penalty
        profile=PROFILES[self.scoring]
        geometry=self.scoring!="legacy"
        merge=self.scoring in ("geometry_coalesced","geometry_isolated")
        shapes=[]
        if geometry:
            for v in vlist:
                work.check("geometry_setup","geometry_vectors",len(v));work.tick("geometry_setup","geometry_pair_cells",len(v)**2)
                if merge:work.tick("geometry_setup","geometry_assignment_cube",len(v)**3)
                shapes.append(prepare(coalesce(v) if merge else v))
        for h,(v,pa,geo) in enumerate(zip(vlist,ppts,costs)):
            n=min(shortlist if h==0 else per_hypothesis,len(self.idx.chars))
            if self.retrieval=="diverse":
                from .coarse_geometry import diverse_candidates
                cand=diverse_candidates(sim[h].max(1),A[h].max(1),R[h].max(1),n)
            else:cand=np.argpartition(-bests[h],n-1)[:n]
            union.update(map(int,cand));scores=[]
            for i in cand:
                variants=[]
                for j in (0,1):
                    key=(int(i),j)
                    if key not in self.cache:self.cache[key]=labeled_points(self.idx.get(i,j))
                    pb=self.cache[key];work.tick('score_rerank','score_cells',len(pa[0])*len(pb[0]));d=cdist(pa[0],pb[0])
                    fine=.5*(pa[1]@d.min(1)+pb[1]@d.min(0))
                    geom=.75*(1-float(sim[h,i,j]))+.25*min(fine/.35,1.)
                    comp=None
                    if geometry:
                        tv=self.idx.get(i,j);m,n=len(v),len(tv)
                        work.check("geometry_rerank","geometry_vectors",n)
                        work.tick("geometry_rerank","geometry_pair_cells",m*n+m*m+n*n)
                        work.tick("geometry_rerank","geometry_assignment_cube",(m+n)**3)
                        # Count the worst-case support fusion work even on a cache hit,
                        # so review decisions do not depend on preceding glyphs.
                        if merge:work.tick("geometry_rerank","geometry_assignment_cube",n**3)
                        if key not in self.shape_cache:
                            shape=prepare(coalesce(tv) if merge else tv)
                            size=sum(a.nbytes for a in vars(shape).values())
                            while self.shape_cache and self.shape_cache_bytes+size>32*1024*1024:
                                _,old_size=self.shape_cache.pop(next(iter(self.shape_cache)))
                                self.shape_cache_bytes-=old_size
                            self.shape_cache[key]=(shape,size);self.shape_cache_bytes+=size
                        shape=self.shape_cache[key][0]
                        lc,rc=compare(shapes[h],shape)
                        geom=profile[0]*(1-float(sim[h,i,j]))+profile[1]*min(fine/.35,1.)+profile[2]*lc+profile[3]*rc
                        comp=dict(local=float(lc),relative=float(rc),cosine=float(sim[h,i,j]),point_distance=float(fine))
                        if self.scoring=="geometry_isolated":
                            isolated=isolated_penalty(shapes[h],shape);geom+=.05*isolated;comp["isolated"]=float(isolated)
                    grouping=group_cost(pa,pb,d)
                    # A small grouping prior, because ink cannot prove pen strokes.
                    total=geom + .025*grouping + .025*geo
                    variants.append((total,geom,grouping,j,comp))
                total,geom,grp,j,comp=min(variants,key=lambda a:a[:4])
                rec=dict(char=self.idx.chars[i],score=float(total),dictionary_score=float(geom),grouping_cost=float(grp),geometry_cost=float(geo),variant=int(j),hypothesis=ids[h])
                if comp is not None:rec['spatial_geometry']=comp
                scores.append(rec)
                if rec['char'] not in byscore or total<byscore[rec['char']]['score']:byscore[rec['char']]=rec
            scores.sort(key=lambda d:(d['score'],d['char']))
            ranks.append(dict(id=ids[h],geometry_cost=float(geo),vectors=v.tolist(),top=scores[:k],dictionary_candidates=len(cand)))
        result=sorted(byscore.values(),key=lambda d:(d['score'],d['char']))[:k];ts=time.perf_counter()
        for h,r in zip(hs,ranks[1:]):
            r.update(choices=h['choices'],paths_px=[p.tolist() for p in h['paths']],traversal_vectors=traversal_vectors(h['paths']) if h.get('retraces') else None,path_arc_ids=h['arc_ids'],coverage=h['coverage'],retraces=h.get('retraces',[]),retrace_prior=h.get('retrace_prior',0.),base_hypothesis=h.get('base_hypothesis'),enumerated_before_budget=h.get('enumerated_before_budget'))
        # Every local option carries geometric score; if a whole-word
        # hypothesis instantiated it, also attach best observed dictionary score.
        for j,l in enumerate(local):
            for o in l['options']:
                evaluated=[h for h in ranks[1:] if h['choices'][j]==o['id']]
                winner=min(evaluated,key=lambda h:h['top'][0]['score']) if evaluated else None
                o['evaluated_global_count']=len(evaluated)
                o['best_global']=dict(hypothesis=winner['id'],**{k:winner['top'][0][k] for k in ('char','score','dictionary_score','grouping_cost')}) if winner else None
        ranked_hypotheses=[dict(id=h['id'],choices=h.get('choices'),geometry_cost=h['geometry_cost'],best=h['top'][0]) for h in sorted(ranks,key=lambda h:(h['top'][0]['score'],h['id']))]
        # Preserve character ranking. For its top label separately rank
        # explicit candidate walks against the actual KanjiVG stroke count.
        ch=result[0]['char'];i=self.idx.chars.index(ch)
        reference_count=len(set(self.idx.get(i,0)[:,5]))
        trajectory_ranking=[]
        for h in ranks[1:]:
            for rec in h['top']:
                if rec['char']!=ch:continue
                v,cost=trajectory_score(rec['score'],len(h['paths_px']),reference_count)
                trajectory_ranking.append(dict(hypothesis=h['id'],char=ch,character_score=rec['score'],
                      dictionary_strokes=reference_count,observed_paths=len(h['paths_px']),stroke_count_cost=cost,trajectory_score=v,retraces=h['retraces']))
        trajectory_ranking.sort(key=lambda x:(x['trajectory_score'],x['hypothesis']))
        return dict(scoring_profile=self.scoring,retrieval_profile=self.retrieval,candidates=result,hypotheses=ranks,ranked_hypotheses=ranked_hypotheses,trajectory_ranking=trajectory_ranking,junctions=local,union_size=len(union),union_chars=[self.idx.chars[i] for i in sorted(union)],timing_ms=dict(graph_vectors=(t1-t)*1000,graph=(tg-t)*1000,**g.candidate_timing_ms,vectorization=(t1-tc)*1000,coarse=(t2-t1)*1000,score_rerank=(ts-t2)*1000,rerank=(time.perf_counter()-t2)*1000,export=(time.perf_counter()-ts)*1000),work_counters=work.counters,graph_stats=work.stats)

def main():
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--boxes');p.add_argument('--archive',default='kanjivg.zip');p.add_argument('--index',default='vector_index.npz');p.add_argument('--aspect',default='aspect_features.npz');p.add_argument('--output',default='retrace_result.json');p.add_argument('--budget',type=int,default=12);p.add_argument('--retrace-budget',type=int,default=8);p.add_argument('--per-hypothesis',type=int,default=40);p.add_argument('--shortlist',type=int,default=128);p.add_argument('--top',type=int,default=10);p.add_argument('--scoring',choices=['legacy','geometry','geometry_strong','geometry_coalesced','geometry_isolated'],default='legacy')
    p.add_argument("--retrieval",choices=["legacy","expanded","relational","diverse"],default="legacy");p.add_argument("--geometry-index",default="geometry_features.npz")
    a=p.parse_args()
    if a.budget<2 or a.retrace_budget<0 or min(a.per_hypothesis,a.shortlist,a.top)<1:p.error('invalid budget')
    idx=Index.build(a.archive,a.index);query=RetraceIndex(CombinedIndex(idx,a.aspect),scoring=a.scoring,retrieval=a.retrieval,geometry_index=a.geometry_index);im,mask,_=read_mask(a.image);boxes=json.load(open(a.boxes)) if a.boxes else None
    if isinstance(boxes,dict):boxes=boxes['boxes']
    results=[]
    for j,box in enumerate(segment(mask,boxes=boxes)):
        x,y,X,Y=box;m=mask[y:Y,x:X]
        try:r=query.query(m,a.budget,a.shortlist,a.per_hypothesis,a.top,a.retrace_budget)
        except GlyphReview as e:
            r=review_result(m,e);r['bbox_px']=box
            if boxes is not None:r['requested_bbox_px']=boxes[j]
            attach_source_coordinates(r,mask,[[1,0,0],[0,1,0]])
            results.append(r);continue
        r['bbox_px']=box;r['path_px_to_image_offset']=[x-2,y-2]
        g=RetraceGraph(m);g.input_mask=m
        if r['trajectory_ranking']:
            chosen=r['trajectory_ranking'][0]
            hh=next(h for h in r['hypotheses'] if h['id']==chosen['hypothesis'])
            r['best_ordered_trajectory']=dict(hypothesis=hh['id'],**order_trajectory(g,[np.asarray(q) for q in hh['paths_px']],chosen['char'],a.archive,(x-2,y-2)))
        else:r['best_ordered_trajectory']={'status':'no_explicit_walk_for_top_character'}
        if boxes is not None:r['requested_bbox_px']=boxes[j]
        attach_source_coordinates(r,mask,[[1,0,0],[0,1,0]])
        results.append(r)
    Path(a.output).write_text(json.dumps({'version':'0.4','glyphs':results,'coverage':coverage_report(mask,results),'warning':'Static ink does not determine pen order or pressure uniquely.'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
