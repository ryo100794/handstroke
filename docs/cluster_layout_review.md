# Geometry-only variable-spacing cluster layout review

Run the established stroke CLI with
`--orientation vertical --cluster-layout-review`.
This adds candidate column centers, variable row boundaries, and candidate
main-ink ownership masks in original coordinates. It never replaces
recognition, the existing layout, or ordered stroke reconstruction.

The density-based method estimates glyph scale from area-weighted original
connected-component extents. Very large frame-connected components and
small marginal components do not vote for centers. Smooth x-density
proposes columns; independent smoothed per-column y-density proposes
rows, with cuts near inter-center gaps penalizing actual foreground
adjacency and density. Small disconnected components near the candidate
core can be retained. The source mask itself is unchanged. Every source
pixel is represented in assigned or residual masks, and every pixel is
also represented in main-candidate or unclassified masks. This is not
automatic semantic classification; candidate masks may contain ruby or
miss genuine strokes. Source-coordinate skeleton boundary audits retain
unassigned and crossing diagnostics, with the existing bounded review.

Independent held-out Kangxi original: prior 35 boxes / 27 matched of 28,
density 28/28, including joining two disconnected marks in 二. Small
dedication ink is still retained in source/unclassified evidence.
Independent ruled p7: prior 32 boxes / 29 matched of 32, density 31/31
matched, mean IoU .701→.753. On fixed existing p6 the prior 27/32
became 31/32 as a separate candidate, but candidate-text boundary contact
0→45; p4/p5 each lose one match and Zhao/Konoe each lose one. Therefore
the optional review is an alternative, never an automatic replacement.

Full-dictionary exploratory recognition separated changing boundaries and
changing masks: p7 old boundaries/old text 7/12 top1/top5, new boundaries
with old text 9/17, new boundaries/new candidate ink 6/10. p6 10/13,
10/13, 3/6; Kangxi visual provisional transcription 6/9 all three.
The candidate mask is not adopted for recognition. Original actual ordered
and residual reconstruction remain independent of the retrieval representation.

Partial pixel labels must be distinguished from actual semantic main ink.
The first p7 hand polygon annotation was frozen, but later figure review
showed some ruby had been included inside those polygons; its measured
410→19 missing labeled pixels is not semantic main-stroke recall.
A separate untouched p8 archival page was then labeled from its original
connected-component atlas: clearly identified main glyph pieces 7,903
pixels, known ruby1,486, pure isolated rule55, ambiguous8,695. This true
partial semantic component label was fixed before p8 candidate scoring.
Old main candidate retained 7,782/7,903 (121 missing), density candidate
retained 7,903/7,903 (0 missing). The old retained 1,697/1,721 observed
labeled-main skeleton nodes and 1,696/1,719 edges; the new retained all,
zero labeled-main crossing edges. However known ruby inclusion rose
47→1,012, with zero known-rule inclusion in both. This tradeoff strongly
requires review-only behavior; no claim about unannotated or ambiguous
pixels. The experimental component-centroid approach retained the same
main labels but included 1,047 ruby pixels, and is not product code.
