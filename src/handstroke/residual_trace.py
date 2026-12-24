"""Lossless skeleton evidence, separate from dictionary-ordered pen strokes.

An unassigned path is an undirected observed graph walk, not a known stroke.
All edges are original skeleton edges. No invented gaps/pen order or speed.
"""
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi

def trace_remaining(p, rows, cols, used_vertices, edge_use, edt, offset, pressure_ref):
    all_edges={tuple(sorted((int(a),int(b)))) for a,b in zip(rows,cols)}
    residual=all_edges-set(edge_use)
    adj=defaultdict(set)
    for a,b in residual:adj[a].add(b);adj[b].add(a)
    pending=set(residual)
    paths=[]
    def walk(a,b):
        path=[a,b];pending.remove(tuple(sorted((a,b))))
        while len(adj[b])==2:
            candidates=[c for c in sorted(adj[b]) if tuple(sorted((b,c))) in pending]
            if not candidates:break
            c=candidates[0];pending.remove(tuple(sorted((b,c))));path.append(c);a,b=b,c
        paths.append(path)
    # Branches/endpoints terminate paths; at degree 2 continue only along
    # existing residual edge. Cycles have arbitrary deterministic start.
    for a in sorted(adj):
        if len(adj[a])!=2:
            for b in sorted(adj[a]):
                if tuple(sorted((a,b))) in pending:walk(a,b)
    while pending:
        a,b=min(pending);walk(a,b)
    contained={a for q in paths for a in q}
    for i in range(len(p)):
        if not used_vertices[i] and i not in contained:paths.append([i])
    out=[]
    for i,q in enumerate(paths,1):
        coords=[]
        for a in q:
            x,y=p[a];width=float(2*edt[int(y),int(x)])
            coords.append(dict(x_px=float(x+offset[0]),y_px=float(y+offset[1]),width_px_raw=width,
                pressure_est=float(np.clip(width/max(pressure_ref,1e-6),.02,1.))))
        out.append(dict(unassigned_path_id=i,stroke_index=None,direction_known=False,order_known=False,
                        speed_px_s_est=None,time_s_est=None,status='unassigned_observed_geometry',points=coords))
    covered=set(np.flatnonzero(used_vertices))|{i for q in paths for i in q}
    generated={tuple(sorted((a,b))) for q in paths for a,b in zip(q[:-1],q[1:])}
    assert generated==residual and len(covered)==len(p)
    return out,dict(ordered_vertex_count=int(np.count_nonzero(used_vertices)),
        ordered_edge_count=len(edge_use),unassigned_vertex_count=len(p)-int(np.count_nonzero(used_vertices)),
        unassigned_edge_count=len(residual),total_vertex_count=len(p),total_edge_count=len(all_edges),
        combined_vertex_coverage=1.0,combined_edge_coverage=1.0,
        repeated_ordered_edges=sum(c>1 for c in edge_use.values()))

def vanished_ink_components(roi,sk,offset):
    """Retain evidence of tiny thresholded components that vanished in thinning."""
    lab,n=ndi.label(roi,structure=np.ones((3,3),int));present=set(lab[sk])
    out=[]
    for i in range(1,n+1):
        if i in present:continue
        y,x=np.nonzero(lab==i)
        out.append(dict(status='thresholded_ink_without_skeleton',stroke_index=None,order_known=False,
                        pixels=[[int(a+offset[0]),int(b+offset[1])] for a,b in zip(x,y)]))
    return out
