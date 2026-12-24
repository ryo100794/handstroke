# Bounded review: real-world brush-page verification

Baseline main 028c3d2217be5a033c083b683e651c3c59130ab1;
recognizer and fixed KanjiVG data unchanged. No query labels were injected.

## Failure profile and behavioral change

Independent unchanged 1885 Takahashi page R0000013 (12 main-body characters)
previously failed to finish recognition; no CER exists. Frozen 800px
body mask (515×696) and 320px counterpart were unchanged by the previous
closed-panel preprocessor. The former contained 11,364 skeleton vertices,
361 arcs, 175 junction cores, and 533 ports (old graph constructor measured
91.55 ms, old base junction 188.43 ms in a separately bounded 20s run).
Explicit iteration-count analysis of the twelve first-wave base hypotheses
found 1,118,598 old branch-loop pair iterations and 1,028 potentially
eligible anchors BEFORE the second wave; these are counted opportunities,
not a completed old exhaustive retrace. At 320px the body still had 4,204
vertices when using the exact frozen mask. We did not rerun the
unbounded old second-wave query.

New production CLI ran full p13 in actual DP, projection, explicit boxes
and frame-preprocessing modes, exit 0 each, around 2 s including index
loading. All four retained one review box: working/source bbox
[24,23,759,652], 92,891 observed foreground pixels, zero uncovered and
zero query-completed pixels, no labels. Explicit requested area
[0,0,800,674] was separately recorded. At 320px the smaller page
reached the graph guard (skeleton_nodes), retained all 15,111 foreground
pixels and also returned no label. Frozen raw and after masks had identical
shape-bound digests and their evidence decoded exactly. This is a measured
safe-review result, NOT an accuracy improvement or a measured fresh CER.

A synthetic 451×14-pixel wide horizontal brush line was not rejected by
aspect. Ranked ー first, 一 second; one provisional reconstructed path.
The visually indistinguishable glyph ambiguity is explicit.

## No ordinary-result regression

Exact original *postprocessed* mask arrays were recovered directly from
their stored binary PNG (no second connected-component filter). Requeried
all 56 prior output regions: six boldly written p11, eleven p12 valley
and thirty-nine p6 valley. 56/56 top-five character label/score arrays
and 56/56 complete fixed-label trajectory JSON matched exactly.
No region exceeded limits. Full base/retrace hypothesis and local-option
serialized JSON hashes also matched exactly for six ordinary brush regions
plus synthetic T/loop/cross (9/9). This tests implementation equivalence
for those inputs, not character or pen-order accuracy.

Typical stage durations (56 cases, upper median / maximum milliseconds):
graph 4.55/19.59; base junction 7.91/52.92; retrace expansion
415.04/2754.30; vectorization 72.02/164.31; coarse scoring 24.25/38.68;
fine reranking 316.03/548.56; export 39.34/136.25; reconstruction
408.48/1236.93. Measured on the Cloud, no general runtime guarantee.

## Another genuine brush source (not a printed teaching facsimile)

市河米庵筆『折手本』(江戸時代・19世紀, 真書千字文), 東京国立博物館所蔵,
文化遺産オンライン https://online.bunka.go.jp/heritages/detail/509881,
ColBase https://jpsearch.go.jp/item/cobas-57876 (credit CC BY). Source
photo 900×300 pixels; fixed main body [0,0,482,300] excluding the right
pen-technique instructions, no character boxes. 15 visible characters.
Default automatic polarity failed with excess foreground on gray paper;
we then explicitly set --polarity dark-ink (no label input) and ran the
actual CLI. Unframed status unchanged; 17 candidate boxes, four exact aligned
matches, edit distance 13, CER 86.7%. All 24,132 observed working ink pixels
were in query-completed boxes. Two provisional paths and 15 review results.
No historical writing order/pressure/speed observed. The poor recognition
accuracy is not hidden; next work is genuine line/character splitting and
ink-vector matching. Raw photograph and crops not committed to Git.

56 unit tests passed (45 previous + 11 additional), including no-score/no-
candidate review, pre-graph rejection, post-graph rejection, early retrace
generation stop, merge rejection, retained singleton, mask roundtrip, source
coordinate evidence, valid wide single line, explicit polarity, and skipped
independent ink query on a review. Actual CLI tested with all segmentation
modes; source mask and evidence readback verified.
