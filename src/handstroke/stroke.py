#!/usr/bin/env python3
"""JPStroke v0.5 independent ink retrieval + dictionary guided walk ranking.
The observed mask determines ink geometry, NOT observed time/pressure/order.
"""
import argparse,json,time,math
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from PIL import Image,ImageDraw
from .jpstroke import load_templates,sha256,thin,read_mask,segment
from .retrace_hypotheses import RetraceGraph,RetraceIndex,order_trajectory,sample_fraction
from .vector_match import Index
from .combined_compare import CombinedIndex
from .reconstruction import reconstruct_from_label
from .segmentation import VectorScoreAdapter,segment_scored
from .page_preprocess import clean_page,panel_line_bounds
from .glyph_budget import GlyphReview,review_result,coverage_report,attach_source_coordinates
S=48
def normal_paths(paths,stretch=False):
    allp=np.concatenate(paths);lo=allp.min(0);hi=allp.max(0);span=hi-lo
    d=max(float(span.max()),1e-6)
    scale=np.maximum(span,.30*d) if stretch else np.array([d,d])
    return [(p-(hi+lo)/2)/scale*(S-9)+(S-1)/2 for p in paths]
def mask_paths(paths,stretch=False):
    im=Image.new('L',(S,S));draw=ImageDraw.Draw(im)
    for p in normal_paths(paths,stretch):
        p=[tuple(z) for z in np.rint(p).astype(int)]
        if len(p)>1:draw.line(p,fill=255,width=1)
        elif p:draw.point(p[0],fill=255)
    return np.asarray(im)>0
def mask_normal(mask,stretch=False):
    # Use skeleton pixels rather than ink thickness; normalise independent of page.
    sk=thin(np.pad(mask,2));yx=np.argwhere(sk);xy=yx[:,::-1].astype(float)
    if not len(xy):raise ValueError('empty ink')
    q=normal_paths([xy],stretch)[0];q=np.rint(q).astype(int)
    out=np.zeros((S,S),bool);out[q[:,1],q[:,0]]=True
    # Sampling high-res centerline into a modest grid may leave gaps; 1px dilation
    # is deliberately not applied until the soft feature, avoiding false connections.
    return out
def feat(m,sigma=1.4):
    a=ndi.gaussian_filter(m.astype(np.float32),sigma).ravel()
    return a/max(float(np.linalg.norm(a)),1e-8)
class InkIndex:
    def __init__(self,archive,chars,cache):
        self.chars=chars
        self.cache=Path(cache);sig=sha256(archive);self.archive=archive
        if self.cache.exists():
            z=np.load(self.cache,allow_pickle=False)
            if str(z['sig'])==sig and z['chars'].tolist()==list(chars) and int(z['version'])==1:
                self.masks=np.unpackbits(z['masks'],axis=-1,count=S).astype(bool);self.features=z['features'];return
        t=load_templates(archive)
        masks=[];features=[]
        for i,c in enumerate(chars):
            m=[mask_paths(t[c],x) for x in (False,True)]
            masks.append(m);features.append([feat(k) for k in m])
            if i and i%1000==0:print('ink index',i,flush=True)
        self.masks=np.asarray(masks,bool);self.features=np.asarray(features,np.float32)
        np.savez_compressed(self.cache,chars=np.asarray(chars),masks=np.packbits(self.masks,axis=-1),features=self.features,sig=sig,version=1)
    def query(self,m,k=100):
        start=time.perf_counter()
        qm=[mask_normal(m,x) for x in (False,True)]
        fq=[feat(x) for x in qm]
        sim=.6*(self.features[:,0]@fq[0])+.4*(self.features[:,1]@fq[1])
        n=min(len(sim),max(140,k));cand=np.argpartition(-sim,n-1)[:n]
        dtq=[ndi.distance_transform_edt(~x) for x in qm]
        out=[]
        for i in cand:
            ds=[]
            for j in (0,1):
                t=self.masks[i,j];d=ndi.distance_transform_edt(~t)
                if not t.any():ds.append(1.);continue
                ds.append(min(.5*(float(d[qm[j]].mean())+float(dtq[j][t].mean()))/8.,1.))
            sc=.65*(1-float(sim[i]))+.35*(.6*ds[0]+.4*ds[1])
            out.append(dict(char=self.chars[i],score=sc,similarity=float(sim[i]),distance=.6*ds[0]+.4*ds[1]))
        out.sort(key=lambda r:(r['score'],r['char']))
        return out[:k],(time.perf_counter()-start)*1e3
def fuse(base,new,weight=.5,k=10):
    # Rank fusion avoids assuming the two distances have calibrated units.
    br={r['char']:i+1 for i,r in enumerate(base)};nr={r['char']:i+1 for i,r in enumerate(new)}
    result=[]
    for c in br.keys()|nr.keys():
        a=(1-weight)/(10+br[c]) if c in br else 0.
        b=weight/(10+nr[c]) if c in nr else 0.
        result.append(dict(char=c,score=-(a+b),vector_rank=br.get(c),ink_rank=nr.get(c)))
    return sorted(result,key=lambda r:(r['score'],r['char']))[:k]
@lru_cache(maxsize=512)
def dict_paths(archive,char):
    return load_templates(archive,char)[char]
def pairs_cost(paths,target,normalize=True):
    p=[np.asarray(q,float) for q in paths];t=[np.asarray(q,float) for q in target]
    if normalize:p=normal_paths(p);t=normal_paths(t)
    ar=np.asarray([sample_fraction(x,48) for x in p]);br=np.asarray([sample_fraction(x,48) for x in t])
    # score divided by scale so values comparable across grid sizes
    cf=np.linalg.norm(ar[:,None]-br[None],axis=-1).mean(-1)/(S-9)
    cr=np.linalg.norm(ar[:,None,::-1]-br[None],axis=-1).mean(-1)/(S-9)
    return cf,cr
def walk_rank(hypotheses,char,archive):
    target=dict_paths(str(archive),char);out=[]
    for h in hypotheses:
        if h['id']=='v02' or not h.get('paths_px'):continue
        p=h['paths_px'];cf,cr=pairs_cost(p,target)
        n,m=cf.shape;cost=np.minimum(cf,cr)
        # Penalise unmatched paths; no fake merge/split of the observed paths.
        C=np.full((n+m,n+m),100.)
        C[:n,:m]=cost;C[n:,m:]=0.
        for i in range(n):C[i,m+i]=.33
        for j in range(m):C[n+j,j]=.33
        rr,cc=linear_sum_assignment(C)
        residual=float(C[rr,cc].sum()/max(n,m))
        score=residual+.025*float(h['geometry_cost'])+.08*abs(n-m)/max(n,m)
        matched=[dict(observed=int(i),dictionary=int(j),reverse=bool(cr[i,j]<cf[i,j]),residual=float(cost[i,j])) for i,j in zip(rr,cc) if i<n and j<m]
        out.append(dict(hypothesis=h['id'],char=char,score=score,shape_residual=residual,observed_paths=n,dictionary_strokes=m,matching=matched))
    return sorted(out,key=lambda r:(r['score'],r['hypothesis']))
def query(v04,ink,mask,archive,weight=0.,precomputed=None):
    try:old=v04.query(mask,k=50) if precomputed is None else precomputed
    except GlyphReview as e:return review_result(mask,e)
    if old.get('status')=='review_budget':return old
    scores,dt=ink.query(mask,100)
    result=fuse(old['candidates'],scores,weight=weight,k=10)
    cr=walk_rank(old['hypotheses'],result[0]['char'],archive)
    return dict(candidates=result,vector_candidates=old['candidates'],ink_candidates=scores[:20],hypotheses=old['hypotheses'],junctions=old['junctions'],trajectory_ranking=cr,legacy_trajectory_ranking=old['trajectory_ranking'],timing_ms={**old['timing_ms'],'independent_ink':dt},pressure_is_relative_estimate=True,speed_and_time_are_synthetic=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--boxes');p.add_argument('--archive',default='kanjivg.zip');p.add_argument('--index',default='vector_index.npz');p.add_argument('--aspect',default='aspect_features.npz');p.add_argument('--ink-index',default='ink_index.npz');p.add_argument('--output',default='stroke_result.json');p.add_argument('--weight',type=float,default=0.);p.add_argument('--orientation',choices=['horizontal','vertical'],default='horizontal');p.add_argument('--segmentation',choices=['vector_dp','projection'],default='vector_dp');p.add_argument('--preprocess',choices=['none','frame','frame_deskew','column_border'],default='none',help='Conservative closed-panel cleanup; default off.');p.add_argument('--polarity',choices=['auto','dark-ink','light-ink'],default='auto',help='Explicit source ink polarity; auto is unchanged.')
    p.add_argument('--scoring',choices=['legacy','geometry','geometry_strong','geometry_coalesced','geometry_isolated'],default='legacy',help='Experimental order-independent geometry reranker.')
    p.add_argument("--retrieval",choices=["legacy","expanded","relational","diverse"],default="legacy");p.add_argument("--geometry-index",default="geometry_features.npz")
    p.add_argument("--weak-ink-review",action="store_true",help="Preserve optional observed weak-ink candidate masks in source coordinates; recognition unchanged.")
    p.add_argument("--ruled-layout-review",action="store_true",help="Record source-coordinate ruled vertical layout and pixel classes; recognition unchanged.")
    p.add_argument("--grid-layout-review",action="store_true",help="Optional grayscale and row-grid hypotheses; requires dark-ink polarity and vertical orientation; no recognition changes.")
    p.add_argument("--slanted-grid-review",action="store_true",help="Bounded two-axis slanted geometric review; dark-ink vertical only; default recognition unchanged.")
    p.add_argument("--cluster-layout-review",action="store_true",help="Optional geometry-only variable-spacing layout/ink ownership review, no default recognition changes.")
    p.add_argument("--component-layout-review",action="store_true",help="Optional exclusive component/side annotation review; no recognition or order changes.")
    p.add_argument("--unruled-flow-review",action="store_true",help="Optional unruled vertical layout alternatives; no recognition or order changes.")
    p.add_argument("--historical-reference-bank",help="Optional local historical shape reference bank; alternatives only, no default recognition/order changes.")
    p.add_argument("--historical-reference-mode",choices=["raster","geometry","hybrid"],default="hybrid")
    p.add_argument("--reference-layout-review",action="store_true",help="Optional reference-assisted layout proposal; never changes recognition/order.")
    p.add_argument("--reference-layout-config",help="Calibration JSON for the supplied historical reference bank.")
    p.add_argument("--reference-catalog-order",choices=["nearest"],help="Optional distinct-page evidence on supplied reference bank; never assigns a label.")
    p.add_argument("--reference-catalog-calibration",help="Optional explicit-ROI review calibration (bank fingerprint and order must match).")
    p.add_argument("--continuous-geometry-review",action="store_true",help="Optional label-free observed skeleton paths with unconfirmed geometric continuations.")
    p.add_argument("--contact-mode",choices=["pen","brush","auto"],help="Optional static contact sweep review; default unchanged, no measured dynamics.")
    p.add_argument("--contact-geometry-review",action="store_true",help="Separate unordered graph contact alternatives; does not affect ordered brush playback.")
    p.add_argument("--glyph-ownership-review",action="store_true",help="Review competing margin-ink ownership masks without changing recognition or ordered strokes.")
    p.add_argument("--component-interval-review",action="store_true",help="Review no-cut disconnected component partitions of an isolated line; not adopted.")
    p.add_argument("--glyph-ownership-rank-review",action="store_true",help="Additionally score margin candidates, never replace recognised glyph or order.")
    p.add_argument("--brush-identity-review",action="store_true",help="Report vector/raster agreement and unconfirmed alternatives, without changing recognition or stroke order.")
    a=p.parse_args()
    if a.glyph_ownership_rank_review:a.glyph_ownership_review=True;
    if (a.contact_mode or a.contact_geometry_review) and a.preprocess!="none":p.error("contact review requires --preprocess none")
    if a.continuous_geometry_review and a.preprocess!="none":p.error("continuous geometry review requires --preprocess none")
    if (a.glyph_ownership_review or a.component_interval_review) and a.preprocess!="none":p.error("glyph ownership review requires --preprocess none")
    if (a.reference_catalog_order or a.reference_catalog_calibration) and not a.historical_reference_bank:p.error("reference catalogue requires --historical-reference-bank")
    if a.reference_catalog_calibration and (not a.reference_catalog_order or not a.boxes):p.error("reference catalogue calibration requires explicit --boxes and --reference-catalog-order")
    if a.reference_layout_review and (not a.historical_reference_bank or not a.reference_layout_config):p.error('--reference-layout-review requires --historical-reference-bank and --reference-layout-config')
    if a.boxes and a.preprocess in ('frame','frame_deskew'):p.error('--preprocess cannot be combined with explicit source boxes')
    idx=Index.build(a.archive,a.index);v=RetraceIndex(CombinedIndex(idx,a.aspect),scoring=a.scoring,retrieval=a.retrieval,geometry_index=a.geometry_index);ii=InkIndex(a.archive,idx.chars,a.ink_index)
    im,mask,threshold=read_mask(a.image,polarity=a.polarity);source_mask=mask;boxes=json.load(open(a.boxes)) if a.boxes else None
    ownership_raw_mask=read_mask(a.image,min_area=1,polarity=a.polarity)[1] if (a.glyph_ownership_review or a.component_interval_review) else None
    historical=None
    historical_meta=None
    catalog_gate=None
    if a.historical_reference_bank:
        from .historical_reference import HistoricalReference
        import hashlib
        bank_path=Path(a.historical_reference_bank)
        historical=HistoricalReference.from_npz(bank_path)
        h=hashlib.sha256()
        with bank_path.open("rb") as f:
            for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
        digest=h.hexdigest()
        historical_meta=dict(reference_bank_sha256=digest,reference_count=len(historical.labels),label_count=len(set(historical.labels)),mode=a.historical_reference_mode,used_for_recognition=False,used_for_ordered_reconstruction=False,warning="Style-dependent, uncalibrated shape alternatives only; label inventory is incomplete, unknown labels can rank incorrectly; no historical pen order inferred.")
    if a.reference_catalog_order:
        from .reference_catalog import EvidenceBank,validated_gate
        historical=EvidenceBank(historical,a.reference_catalog_order)
        historical_meta['catalog_order']=a.reference_catalog_order
        historical_meta['catalog_support']='distinct reference pages; source domain is caller supplied'
        if a.reference_catalog_calibration:
            cg=json.loads(Path(a.reference_catalog_calibration).read_text())
            catalog_gate=validated_gate(cg,historical_meta['reference_bank_sha256'],a.reference_catalog_order)
            historical_meta['catalog_gate']=catalog_gate
    reference_layout_review=None
    if a.reference_layout_review:
        from .reference_layout import source_reference_layout_review
        config=json.loads(Path(a.reference_layout_config).read_text())
        reference_layout_review=source_reference_layout_review(im,source_mask,historical,config,historical_meta["reference_bank_sha256"],a.orientation,a.polarity)
    flow_review=None
    if a.unruled_flow_review:
        from .flow_layout import source_flow_review
        flow_review=source_flow_review(im,source_mask,a.orientation,a.polarity)
    component_review=None
    if a.component_layout_review:
        from .component_layout import source_component_review
        component_review=source_component_review(source_mask,a.orientation)
    cluster_review=None
    if a.cluster_layout_review:
        from .cluster_layout import source_cluster_review
        cluster_review=source_cluster_review(source_mask,a.orientation)
    slanted_review=None
    if a.slanted_grid_review:
        from .slanted_layout import source_slanted_review
        slanted_review=source_slanted_review(im,source_mask,a.orientation,a.polarity)
    grid_review=None
    if a.grid_layout_review:
        from .grid_layout import source_grid_review
        grid_review=source_grid_review(im,source_mask,a.orientation,a.polarity)
    layout_review=None
    if a.ruled_layout_review:
        from .ruled_layout import source_layout_review
        layout_review=source_layout_review(source_mask,a.orientation)
    weak_review=None
    if a.weak_ink_review:
        from .weak_ink import source_review
        weak_review=source_review(im,source_mask,threshold,a.polarity)
    preprocessing={'method':'none','working_to_source':[[1.,0.,0.],[0.,1.,0.]]}
    if a.preprocess=='column_border':
        from .column_border import clean_column
        mask,meta=clean_column(mask);preprocessing.update(meta,method='column_border')
    elif a.preprocess!='none':mask,preprocessing=clean_page(mask,deskew=a.preprocess=='frame_deskew')
    preprocessing['input_polarity']=a.polarity
    preprocessing['input_threshold']=threshold
    if isinstance(boxes,dict):boxes=boxes['boxes']
    results=[];adapter=VectorScoreAdapter(v)
    if boxes is None and a.segmentation=='vector_dp':
        line_bounds=None
        if preprocessing.get('status','').startswith('removed'):
            line_bounds,preprocessing['line_partition']=panel_line_bounds(mask,a.orientation)
        actual,segmentation=segment_scored(mask,adapter,a.orientation,line_bounds=line_bounds)
    else:
        actual=segment(mask,orientation=a.orientation,boxes=boxes);segmentation=[]
    for i,box in enumerate(actual):
        x,y,X,Y=box;m=mask[y:Y,x:X]
        decision=adapter.query(m)
        if decision.get('status')=='review_budget':
            # The adapter already guarded every DP/projection/explicit ROI.
            # Do not perform independent ink lookup or reconstruction, and
            # do not substitute a label for an unqueried region.
            r=dict(decision);r['bbox_px']=box
        else:
            r=query(v,ii,m,a.archive,a.weight,precomputed=decision);r['bbox_px']=box;r['path_px_to_image_offset']=[x-2,y-2]
            # Recognition is now fixed. No search hypothesis is consumed here.
            t=time.perf_counter()
            r['best_ordered_trajectory']=reconstruct_from_label(m,r['candidates'][0]['char'],a.archive,(x,y))
            r['timing_ms']['reconstruction']=(time.perf_counter()-t)*1000
            r['status']='candidate_ranked'
            r['work_counters']=decision.get('work_counters',{})
            r['graph_stats']=decision.get('graph_stats',{})
        if a.brush_identity_review:
            from .brush_identification import identity_review
            r["brush_identity_review"]=identity_review(r.get("vector_candidates",[]),r.get("ink_candidates",[]))
        if a.continuous_geometry_review:
            if decision.get('status')=='review_budget':
                from .glyph_budget import mask_evidence
                r['continuous_geometry_review']=dict(status='review_budget',source=mask_evidence(m),origin_px=[x,y],used_for_recognition=False,used_for_ordered_reconstruction=False,historical_order_observed=False)
            else:
                from .continuous_geometry import continuous_geometry_review
                r['continuous_geometry_review']=continuous_geometry_review(m,(x,y))
        if a.contact_mode:
            from .brush_fit import ordered_contact_review
            from .glyph_budget import mask_evidence
            r['contact_review']=dict(status='review_budget',source=mask_evidence(m),origin_px=[x,y],used_for_recognition=False,used_for_ordered_reconstruction=False) if decision.get('status')=='review_budget' else ordered_contact_review(m,r['best_ordered_trajectory'],(x,y),a.contact_mode,grayscale=np.asarray(im.convert('L'))[y:Y,x:X],dictionary_archive=a.archive)
        if a.contact_geometry_review:
            from .brush_fit import contact_review
            from .glyph_budget import mask_evidence
            r['contact_geometry_review']=dict(status='review_budget',source=mask_evidence(m),origin_px=[x,y],used_for_recognition=False,used_for_ordered_reconstruction=False) if decision.get('status')=='review_budget' else contact_review(m,(x,y),a.contact_mode or 'brush')
        if historical is not None:
            candidates=[] if decision.get('status')=='review_budget' else historical.query(m,a.historical_reference_mode,k=5)
            status='not_run_review_budget' if decision.get('status')=='review_budget' else 'shape_candidates_unconfirmed' if candidates else 'insufficient_observed_shape'
            r['historical_reference_review']=dict(status=status,candidates=candidates,used_for_recognition=False,used_for_ordered_reconstruction=False)
            if catalog_gate is not None:
                from .reference_catalog import accept
                r['historical_reference_review']['open_set_review_gate_pass']=accept(candidates,catalog_gate)
                r['historical_reference_review']['confirmed_label']=None
        if a.glyph_ownership_review:
            from .glyph_ownership import ownership_hypotheses
            # Explicit requested window is kept, not the tight box used for scoring.
            rawbox=boxes[i] if boxes is not None else box
            bx,by,bX,bY=map(int,rawbox)
            r['glyph_ownership_review']=ownership_hypotheses(ownership_raw_mask[by:bY,bx:bX])
            r['glyph_ownership_review']['window_bbox_px']=[bx,by,bX,bY]
            if a.glyph_ownership_rank_review:
                from .glyph_ownership import rank_ownership_candidates
                r['glyph_ownership_review']['ranking_review']=rank_ownership_candidates(r['glyph_ownership_review'],adapter.query)
        if boxes is not None:r['requested_bbox_px']=boxes[i]
        attach_source_coordinates(r,source_mask,preprocessing['working_to_source'])
        results.append(r)
    payload=dict(version='0.7',scoring_profile=a.scoring,retrieval_profile=a.retrieval,glyphs=results,preprocessing=preprocessing,coverage=coverage_report(mask,results),segmentation=dict(method='explicit_boxes' if boxes is not None else ('vector_score_DP' if a.segmentation=='vector_dp' else 'projection'),lines=segmentation),warning='Static ink: historical pen order, force and timing unobserved. Speed/time are synthetic and pressure is relative width-based.')
    if a.component_interval_review:
        from .glyph_ownership import component_interval_review
        payload['component_interval_review']=component_interval_review(ownership_raw_mask,a.orientation)
    if weak_review is not None:payload['weak_ink_review']=weak_review
    if layout_review is not None:payload['ruled_layout_review']=layout_review
    if grid_review is not None:payload['grid_layout_review']=grid_review
    if slanted_review is not None:payload['slanted_grid_review']=slanted_review
    if cluster_review is not None:payload['cluster_layout_review']=cluster_review
    if component_review is not None:payload['component_layout_review']=component_review
    if flow_review is not None:payload['unruled_flow_review']=flow_review
    if historical_meta is not None:payload['historical_reference_review']=historical_meta
    if reference_layout_review is not None:payload['reference_layout_review']=reference_layout_review
    Path(a.output).write_text(json.dumps(payload,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
