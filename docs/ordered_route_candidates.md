# Ordered skeleton route alternatives (review only)

This optional module runs after the existing character candidate. It
does not change recognition ranking, default ordered reconstruction,
or brush simulation. It holds the original graph, baseline fragments
and unassigned graph inventory intact. All alternative edges are
asserted to be real directed skeleton edges. Four bounded direction-
aware anchor DPs and one reversed-order diagnostic supplement the
existing route; duplicate paths are collapsed. A reversal is never
eligible as a dictionary-forward suggestion. The score combines order-
sensitive resampled distance, bidirectional guide distance, endpoint
error, repeated and other-allocated edges, crossing backtrack,
multi-pixel start tangent, weak local backward ink cue, length ratio,
unsupported guide and explicit gaps. Candidate entry geometry is a
separate local observation, not a physical brush fit. Ambiguous sharp
entry is unresolved; non-horizontal cue not applicable is not a claim
of wrong order. New path selection is a review status only. No source
stroke or historical order is manufactured. Known graph and crop
budgets are checked before expensive routing.

Usage (automatic top candidate review, not a forced/confirmed label):
```bash
PYTHONPATH=src python -m handstroke.ordered_route_candidates input.png review.json --index-dir INDEX
```
An explicit --label-review is retained as a separate diagnostic. The
normal recognition ranking and real motion assumptions are independent.

Development real brush examples: 名2 retains three different
dictionary-forward candidates and a reversed diagnostic. Every
forward candidate gives ambiguous local ink apex direction 99.4623 deg.
Thus no selected entry, no replacement of current motion. 名5、形1/2、立5
retain existing route.

Evaluation: 24 newly selected Tomoe coordinate glyphs excluded from
prior 12 and previous deterministic v0.5 selection; rendered from
ordered coordinate data (not measured handwriting timing/pressure).
Auto recognition unchanged 15/24 correct. Total true 152 ordered
strokes; 98 dictionary candidates for correctly recognized glyphs.
Existing correct chronology/index/shape/direction 66; hypothetical
preferred route substitutions 70 (+爪4、折5、艮4、圃2), binary threshold
regressions 0; 房7 increases error .0145→.0564 but remains within
threshold. Single-route criterion <= .15 normalized mean error and
forward+0.005<reverse at same true stroke index. 39/98 remain
unresolved; only 59 review routes not unresolved, 53/59 correct. This
is not a calibrated confidence or automatic adoption. Explicit
fixed-label geometric comparison is 105→111 correct / 152 independent
true strokes (157 dictionary candidates, differing stroke counts);
57 unresolved, 100 not unresolved with 87 correct.

Real independent brush evaluation for this route method: 10 prior Li
Ruiqing held-out bounding crops; unchanged recognition 4/10; correctly
recognized 50 dictionary strokes (25 retain,4 preferred review,21
unresolved). No independently observed historical stroke chronology
for Li, so no stroke order ground truth claim. On 47 actual reviews
(including dev, wrong-label fixed diagnostics, and CLI), baseline
combined vertex and edge coverage were 100%; 393 stems and 1,362
candidate routes, max 6 per stroke. All candidates obey observed edge
invariant. The source masks and automatic rank outputs are preserved
separately. New data and results excluded from public code repository.
