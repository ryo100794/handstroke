"""Review-only ownership hypotheses for detached fragments at glyph margins.

Source pixels and original graph are immutable. No character labels or
recognition ranks are consulted by the geometric candidate generator.
"""
import numpy as np
from scipy import ndimage as ndi
from .glyph_budget import mask_evidence


def ownership_hypotheses(mask, max_pixels=100_000):
    m = np.asarray(mask, bool)
    if m.ndim != 2:
        raise ValueError("expected 2D mask")
    original = mask_evidence(m)
    if m.size > max_pixels:
        return dict(status="review_budget", source=original, candidates=[])
    h, w = m.shape
    labels, n = ndi.label(m, np.ones((3, 3), dtype=int))
    if not n:
        return dict(status="empty", source=original, candidates=[])
    counts = np.bincount(labels.ravel(), minlength=n+1)
    observed = int(m.sum())
    widest = ndi.distance_transform_edt(m)
    radius = float(np.median(widest[m]))
    objects = ndi.find_objects(labels)
    records = []
    candidates = {}
    # The complete original remains a first-class competing hypothesis.
    candidates["original"] = ()
    eligible = {}
    for side in ("top", "bottom", "left", "right"):
        ids = []
        for i, sl in enumerate(objects, 1):
            y, x = sl
            touch = {"top": y.start==0, "bottom": y.stop==h,
                     "left": x.start==0, "right": x.stop==w}[side]
            margin = {"top":y.stop/h, "bottom":(h-y.start)/h,
                      "left":x.stop/w, "right":(w-x.start)/w}[side]
            if touch and margin <= .20 and counts[i] <= .22*observed:
                ids.append(i)
        # Side-level cluster. Multiple slivers from one neighbouring character
        # are kept together; no new joined strokes or automatic exclusion.
        if not ids or sum(counts[z] for z in ids) > .28*observed:
            continue
        other = m & ~np.isin(labels, ids)
        if not other.any():
            continue
        distances = ndi.distance_transform_edt(~other)
        gap = float(distances[np.isin(labels, ids)].min())
        if gap < max(2., 1.25*radius):
            continue
        eligible[side] = tuple(ids)
        candidates["margin_"+side] = tuple(ids)
        records.append(dict(side=side,components=ids,gap_px=gap,
                            removed_pixels=int(sum(counts[z]for z in ids))))
    union = tuple(sorted(set().union(*map(set, eligible.values())))) if eligible else ()
    if union and sum(counts[i]for i in union) <= .30*observed:
        if union not in candidates.values():
            candidates["margin_union"] = union
    out=[]
    for key, ids in candidates.items():
        foreign = np.isin(labels, ids) if ids else np.zeros_like(m)
        # All source ink is accounted for; unassigned foreign candidate is not
        # asserted to be unrelated to the true glyph or discarded.
        proposed = m & ~foreign
        assert np.array_equal(proposed|foreign,m) and not np.any(proposed&foreign)
        out.append(dict(id=key, component_ids=list(ids),
                        glyph_candidate=mask_evidence(proposed),
                        other_or_uncertain_candidate=mask_evidence(foreign),
                        proposed_pixels=int(proposed.sum()),
                        other_or_uncertain_pixels=int(foreign.sum()),
                        all_observed_ink_retained=True,
                        label_known=False, ownership_confirmed=False,
                        used_for_recognition=False, used_for_ordered_reconstruction=False))
    return dict(status="ownership_review",source=original,candidates=out,
                component_count=int(n),eligible_sides=records,
                source_graph_modified=False,
                warning="Border slivers may be genuine dots or disconnected strokes; all masks are competing unconfirmed hypotheses.")


def component_interval_review(mask, orientation="horizontal", max_pixels=500_000):
    """Unconfirmed one-line boxes from disjoint connected-component axis ranges.

    Adjacent half-open ranges stay separate even when projection has no blank
    row/column. A true multi-component letter may span more than one range;
    this is a partition proposal, never an adopted character segmentation.
    """
    m=np.asarray(mask,bool)
    if m.ndim!=2 or orientation not in ("horizontal","vertical"):
        raise ValueError("expected 2D mask and horizontal/vertical orientation")
    source=mask_evidence(m)
    if m.size>max_pixels:
        return dict(status="review_budget",source=source,boxes=[])
    a=m if orientation=="horizontal" else m.T
    labels,n=ndi.label(a,np.ones((3,3),int))
    ranges=sorted((s[1].start,s[1].stop)for s in ndi.find_objects(labels))
    intervals=[]
    for x,X in ranges:
        if intervals and x<intervals[-1][1]:
            intervals[-1][1]=max(intervals[-1][1],X)
        else:
            intervals.append([x,X])
    if len(intervals)>256:
        return dict(status="review_budget",source=source,boxes=[])
    boxes=[];parts=[];assigned=np.zeros_like(m)
    for x,X in intervals:
        yy,xx=np.nonzero(a[:,x:X])
        if not len(xx):continue
        b=[x+int(xx.min()),int(yy.min()),x+int(xx.max()+1),int(yy.max()+1)]
        if orientation=="vertical":b=[b[1],b[0],b[3],b[2]]
        x0,y0,x1,y1=b;crop=m[y0:y1,x0:x1]
        assert not np.any(assigned[y0:y1,x0:x1]&crop)
        assigned[y0:y1,x0:x1]|=crop
        boxes.append(b);parts.append(dict(bbox_px=b,source_ink=mask_evidence(crop)))
    residual=m&~assigned
    assert np.array_equal(assigned|residual,m)
    return dict(status="single_line_component_intervals_review",
                orientation=orientation,source=source,boxes=boxes,parts=parts,
                residual_source=mask_evidence(residual),source_components=int(n),
                source_connected_components_split=0,
                connected_components_protected=True,
                all_observed_ink_retained=True,confirmed=False,
                used_for_recognition=False,used_for_ordered_reconstruction=False,
                warning="Single-line review; overlapping components are grouped and non-overlapping components may still belong to one character.")


def rank_ownership_candidates(review, scorer, removed_penalty=.25):
    """Score unconfirmed candidate masks; preserve original recognition.

    The scorer receives only a candidate mask with legacy tiny-component
    filtering and tight crop. No labelled truth is supplied. A finite score
    is optional; unsafe/review-budget queries cannot rank as recognised.
    """
    import base64
    if removed_penalty<0:
        raise ValueError("removed penalty must be nonnegative")
    source_pixels=review.get("source",{}).get("mask_ink_pixels",0)
    rows=[]
    for candidate in review.get("candidates",[]):
        e=candidate["glyph_candidate"];h,w=e["mask_shape_px"]
        m=np.unpackbits(np.frombuffer(base64.b64decode(e["mask_packbits_base64"]),dtype=np.uint8))[:h*w].reshape(h,w).astype(bool)
        labels,_=ndi.label(m,np.ones((3,3)));sizes=np.bincount(labels.ravel());keep=sizes>=3;keep[0]=False
        q=keep[labels];yy,xx=np.nonzero(q)
        if not len(xx):
            rows.append(dict(id=candidate["id"],status="empty_after_legacy_filter"));continue
        r=scorer(q[yy.min():yy.max()+1,xx.min():xx.max()+1])
        scored=r.get("candidates",[])
        if not scored or r.get("status")=="review_budget":
            rows.append(dict(id=candidate["id"],status="review_budget_or_unranked"));continue
        fraction=candidate["other_or_uncertain_pixels"]/max(1,source_pixels)
        cost=float(scored[0]["score"])+removed_penalty*fraction
        if not np.isfinite(cost):
            rows.append(dict(id=candidate["id"],status="invalid_score"));continue
        rows.append(dict(id=candidate["id"],status="ranked_review",
                         recognition_distance=float(scored[0]["score"]),
                         uncertainty_fraction=fraction,review_score=cost,
                         candidates=[dict(char=x["char"],score=x["score"])for x in scored[:10]]))
    rows.sort(key=lambda r:(r.get("review_score",float("inf")),r["id"]!="original",r["id"]))
    return dict(status="ranked_review_only",ranking=rows,
                removed_penalty=removed_penalty,confirmed=False,
                used_for_recognition=False,used_for_ordered_reconstruction=False)
