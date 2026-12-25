"""Label-independent, undirected observed-skeleton continuation review.
This module does not recover historical pen order, pressure or velocity.
"""
from collections import Counter
import numpy as np
from .jpstroke import thin,graph
from .glyph_budget import mask_evidence
from .residual_trace import vanished_ink_components
def edge(a,b):return tuple(sorted((a,b)))
def geom_paths(p,rows,cols,degree):
    """All edges traced; optional geometric collinearity, no label/direction/order."""
    edges={edge(int(a),int(b))for a,b in zip(rows,cols)}
    adj={i:[]for i in range(len(p))}
    for a,b in sorted(edges):adj[a].append(b);adj[b].append(a)
    trans={};pairs=[];ambiguous=0
    def direction(v,u):
        prev,cur=v,u
        for _ in range(4):
            if len(adj[cur])!=2:break
            n=next(x for x in adj[cur]if x!=prev)
            if n==v:break
            prev,cur=cur,n
        x=p[cur]-p[v];return x/max(np.linalg.norm(x),1e-12)
    for v,neigh in adj.items():
        if len(neigh)==2:
            a,b=neigh;trans[v,a]=b;trans[v,b]=a
        if len(neigh)<3:continue
        vectors={u:direction(v,u)for u in neigh}
        options=sorted((float(vectors[a]@vectors[b]),a,b)for i,a in enumerate(neigh)for b in neigh[i+1:])
        active=set(neigh)
        for score,a,b in options:
            if a not in active or b not in active or score>-.7071068:continue
            competitors=[x[0]for x in options if x[1]in active and x[2]in active and (a in x[1:]or b in x[1:]) and x[1:]!=(a,b)]
            # Reject an ambiguous nearest continuation, not all branches.
            if competitors and min(competitors)-score<.12:ambiguous+=1;continue
            trans[v,a]=b;trans[v,b]=a;active-={a,b};pairs.append((v,a,b,score))
    todo=set(edges);paths=[]
    def forward(a,b):
        path=[a,b];todo.remove(edge(a,b))
        while (b,a)in trans:
            c=trans[b,a]
            if edge(b,c)not in todo:break
            todo.remove(edge(b,c));path.append(c);a,b=b,c
        return path
    for a,b in sorted(edges):
        if edge(a,b)not in todo:continue
        if (a,b)not in trans:paths.append(forward(a,b))
        elif (b,a)not in trans:paths.append(forward(b,a))
    while todo:
        a,b=min(todo);paths.append(forward(a,b))
    paths += [[i]for i,n in adj.items()if not n]
    v={a for q in paths for a in q};e=Counter(edge(a,b)for q in paths for a,b in zip(q,q[1:]));assert v==set(range(len(p))) and set(e)==edges and max(e.values(),default=1)==1
    actual={(b,min(a,c),max(a,c))for q in paths for a,b,c in zip(q,q[1:],q[2:])}
    observed=sum((v,min(a,b),max(a,b))in actual for v,a,b,_ in pairs)
    # A closed path could have its start at a junction, so the wrap pair may
    # be represented by first/last endpoints rather than interior.
    return paths,pairs,dict(geometry_paths=len(paths),geometric_pairs=len(pairs),pairs_in_path_interior=observed,ambiguous_alternatives=ambiguous,total_vertices=len(p),total_edges=len(edges),geometry_vertices=len(v),geometry_edges=len(e),geometry_repeated_edges=sum(n>1 for n in e.values()))

def continuous_geometry_review(mask,origin=(0,0),max_pixels=1_000_000,max_vertices=6000):
    """Preserve every observed mask pixel and every skeleton edge; a clear
    near-collinear continuation at a junction is merely a geometric candidate.
    No source labels, dictionary paths, ordering or directions are consulted.
    """
    m=np.asarray(mask,bool)
    if m.ndim!=2:raise ValueError('expected two-dimensional mask')
    source=mask_evidence(m);common=dict(source=source,origin_px=list(map(int,origin)),coordinates='source pixel positions',direction_known=False,order_known=False,historical_order_observed=False,used_for_recognition=False,used_for_ordered_reconstruction=False)
    if m.size>max_pixels:return dict(common,status='review_budget',source_unassigned=source)
    sk=thin(np.pad(m,1));p,r,c,l,degree=graph(sk)
    if len(p)>max_vertices or not len(p):return dict(common,status='review_budget'if len(p)>max_vertices else'empty_skeleton',source_unassigned=source)
    paths,pairs,stats=geom_paths(p,r,c,degree);offset=np.array(origin)-1
    assert stats['total_vertices']==stats['geometry_vertices'] and stats['total_edges']==stats['geometry_edges'] and stats['geometry_repeated_edges']==0
    return dict(common,status='geometry_candidates_unordered',stats=stats,paths=[dict(points_px=(p[q]+offset).astype(int).tolist(),direction_known=False,order_known=False)for q in paths],
        junction_continuations=[dict(junction=(p[v]+offset).astype(int).tolist(),arms=[(p[a]+offset).astype(int).tolist(),(p[b]+offset).astype(int).tolist()],axis_cosine=score,confirmed=False)for v,a,b,score in pairs],
        vanished_ink=vanished_ink_components(np.pad(m,1),sk,tuple(offset)),warning='Undirected geometric continuation candidates only. Not recovered historical strokes or order; all source-mask evidence retained.')
