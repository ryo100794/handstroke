"""Optional, order-free cross-representation identity review.

No candidate changes the recognised label, source graph or dictionary order.
Agreement is evidence, not a calibrated probability.
"""
def identity_review(vector, ink, *, margin=.03, limit=20):
    if limit<2 or margin<0: raise ValueError("invalid review parameters")
    v=list(vector[:limit]); i=list(ink[:limit])
    def gap(a):
        return float(a[1]["score"]-a[0]["score"]) if len(a)>=2 else None
    vgap,igap=gap(v),gap(i)
    same=bool(v and i and v[0]["char"]==i[0]["char"])
    accepted=bool(same and vgap is not None and igap is not None and vgap>=margin and igap>=margin)
    vr={r["char"]:n for n,r in enumerate(v,1)}
    ir={r["char"]:n for n,r in enumerate(i,1)}
    rows=[dict(char=c,vector_rank=vr.get(c),ink_rank=ir.get(c),score=1/(10+vr[c]) if c in vr else 0.) for c in sorted(vr.keys()|ir.keys())]
    for r in rows:
        if r["ink_rank"] is not None:r["score"]+=1/(10+r["ink_rank"])
    rows.sort(key=lambda r:(-r["score"],r["char"]))
    return dict(status="agreement_review" if accepted else "unconfirmed",candidate=v[0]["char"] if accepted else None,
                vector_top=v[0]["char"] if v else None,ink_top=i[0]["char"] if i else None,
                vector_gap=vgap,ink_gap=igap,agreement=same,threshold=margin,alternatives=rows,
                probability=None,recognition_changed=False,stroke_order_changed=False)
