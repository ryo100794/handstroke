"""Deterministic work limits for a candidate glyph, independent of its label.

Limits classify computationally oversized/complex regions as REVIEW, not as a
character. They bound selected expensive stages, not wall-clock duration.
"""
from dataclasses import dataclass,asdict
import base64,hashlib
import numpy as np

@dataclass(frozen=True)
class GlyphLimits:
    crop_pixels: int=180_000
    ink_pixels: int=32_000
    skeleton_nodes: int=2_400
    skeleton_edges: int=4_000
    junction_cores: int=64
    arcs: int=160
    total_ports: int=256
    ports_per_core: int=12
    local_option_estimate: int=50_000
    retrace_anchor_attempts: int=12_000
    retrace_generated: int=3_000
    retrace_node_work: int=18_000_000
    retrace_materialized_nodes: int=6_000_000
    hypotheses: int=64
    query_sample_points: int=1_500
    total_query_sample_points: int=30_000
    score_cells: int=180_000_000
    geometry_vectors: int=128
    geometry_pair_cells: int=18_000_000
    geometry_assignment_cube: int=1_800_000_000
    # Dictionary reranking and beam config can otherwise be increased without
    # limit by a diagnostic CLI; default values are far inside these ceilings.
    shortlist: int=512
    per_hypothesis: int=256
    returned_k: int=256

DEFAULT_GLYPH_LIMITS=GlyphLimits()

class GlyphReview(Exception):
    """An intentional no-recognition outcome. The original observed ROI stays."""
    def __init__(self,stage,reason,observed,limit,stats=None,counters=None):
        super().__init__(f'{stage}: {reason} {observed}>{limit}')
        self.details=dict(status='review_budget',stage=stage,reason=reason,
                          observed=int(observed),limit=int(limit),
                          graph_stats=dict(stats or {}),work_counters=dict(counters or {}))

def mask_evidence(mask):
    m=np.ascontiguousarray(mask,dtype=bool)
    bits=np.packbits(m,axis=None,bitorder='big').tobytes()
    # Shape belongs to the digest; trailing byte pad cannot alias another ROI.
    h,w=m.shape
    digest=hashlib.sha256(f'{h},{w};'.encode('ascii')+bits).hexdigest()
    return dict(mask_shape_px=[h,w],mask_ink_pixels=int(m.sum()),
                mask_sha256=digest,mask_digest_format='sha256(ascii(height,width;) + packed bytes)',
                mask_encoding='base64(np.packbits(row-major bool, bitorder=big))',
                mask_packbits_base64=base64.b64encode(bits).decode('ascii'))

def review_result(mask,review):
    return dict(status='review_budget',candidates=[],hypotheses=[],
                review={**review.details,**mask_evidence(mask)},
                recognition_score=None,recognized_character=None,
                best_ordered_trajectory=dict(status='not_run_review_budget',
                                             historical_order_observed=False),
                timing_ms={})

class WorkBudget:
    def __init__(self,limits=DEFAULT_GLYPH_LIMITS):
        self.limits=limits;self.stats={};self.counters={}
    def check(self,stage,key,value):
        value=int(value);limit=int(getattr(self.limits,key))
        if value>limit:raise GlyphReview(stage,key,value,limit,self.stats,self.counters)
    def tick(self,stage,key,value=1):
        self.counters[key]=self.counters.get(key,0)+int(value)
        self.check(stage,key,self.counters[key])
    def preflight(self,mask):
        m=np.asarray(mask,bool)
        if m.ndim!=2:raise ValueError('candidate mask must be two-dimensional')
        self.stats.update(crop_shape_px=list(m.shape),crop_pixels=int(m.size),ink_pixels=int(m.sum()))
        self.check('crop_preflight','crop_pixels',m.size)
        self.check('crop_preflight','ink_pixels',self.stats['ink_pixels'])
    def graph(self,g):
        ports=[len(p) for p in g.ports]
        self.stats.update(skeleton_nodes=len(g.p),skeleton_edges=len(g.all_edges),
                          junction_cores=len(g.cores),arcs=len(g.arcs),
                          total_ports=sum(ports),ports_per_core=max(ports,default=0))
        # Number of partial pairings of n ports, A(n)=A(n-1)+(n-1)A(n-2).
        # For larger n the existing beam can yield at most n*128 completed
        # states; bound aggregate alternatives with the observed core count.
        def partial(n):
            if n>8:return n*128
            a,b=1,1
            for k in range(2,n+1):a,b=b,b+(k-1)*a
            return b
        self.stats['local_option_estimate']=sum(partial(n) for n in ports)
        for k in ('skeleton_nodes','skeleton_edges','junction_cores','arcs','total_ports','ports_per_core','local_option_estimate'):
            self.check('graph_preflight',k,self.stats[k])

def coverage_report(mask,records):
    """Segmentation coverage, NOT correctness or skeleton/trajectory coverage."""
    m=np.asarray(mask,bool);covered=np.zeros(m.shape,bool);accepted=np.zeros(m.shape,bool);review=np.zeros(m.shape,bool)
    for r in records:
        x,y,X,Y=r['bbox_px'];a=m[y:Y,x:X];covered[y:Y,x:X]|=a
        dst=review if r.get('status')=='review_budget' else accepted
        dst[y:Y,x:X]|=a
    n=int(m.sum());u=int((m&~covered).sum())
    return dict(working_ink_pixels=n,covered_ink_pixels=n-u,uncovered_ink_pixels=u,
                query_completed_ink_pixels=int(accepted.sum()),review_ink_pixels=int(review.sum()),
                overlap_query_and_review_ink_pixels=int((accepted&review).sum()),
                query_completed_boxes=int(sum(r.get('status')!='review_budget' for r in records)),
                review_boxes=int(sum(r.get('status')=='review_budget' for r in records)),
                note='Foreground ROI coverage only; query completed does not mean correct character or historical stroke order.')

def attach_source_coordinates(record,source_mask,working_to_source):
    """Attach source-space enclosing ROI and exact review-mask readback.

    The affine maps pixel centers. Transform the four half-pixel-separated
    working box edges, then enclose their source-space quadrilateral. A
    deskewed crop may differ from the original source raster, so both masks
    are recorded for review (deduplicated when bytes/shape are identical).
    """
    x,y,X,Y=record['bbox_px'];src=np.asarray(source_mask,bool);H,W=src.shape
    edges=np.array([[x-.5,y-.5,1],[X-.5,y-.5,1],[X-.5,Y-.5,1],[x-.5,Y-.5,1]],float)
    pts=edges@np.asarray(working_to_source,float).T
    lo=np.maximum(0,np.floor(pts.min(0)+.5+1e-8).astype(int))
    hi=np.minimum([W,H],np.ceil(pts.max(0)+.5-1e-8).astype(int))
    sx,sy=int(lo[0]),int(lo[1]);sX,sY=int(hi[0]),int(hi[1])
    record['source_bbox_px']=[sx,sy,sX,sY]
    record['source_quad_edge_px']=pts.tolist()
    if record.get('status')=='review_budget':
        ev=mask_evidence(src[sy:sY,sx:sX])
        if ev['mask_sha256']==record['review']['mask_sha256']:
            record['source_review_mask']={'same_as_working_mask':True,'mask_sha256':ev['mask_sha256'],
                                          'mask_shape_px':ev['mask_shape_px'],'mask_ink_pixels':ev['mask_ink_pixels']}
        else:record['source_review_mask']={'same_as_working_mask':False,**ev}
    return record
