# Coarse retrieval and residual borders (experimental recovery)

The existing default `--retrieval legacy` and existing default scoring are
unchanged. Optional `expanded` doubles candidate count with the original
similarity; `relational` uses the same original count and new blended
similarity; `diverse` uses the same count as expanded while retaining half
of the budget from old similarity and adding independent axis, relation,
and blended candidates. Fine scoring is identical in each comparison.

`--preprocess column_border` only processes tall multi-glyph column images.
It removes detached, near-linear edge components at least 1.5 column
widths long and at most .16 widths broad. Attached ink and short marks
remain. No ground-truth labels enter cleanup, features, or candidate ranking.

The original 576D cosine retrieval is retained. New features per dictionary
variant (6,623 characters × 2): 200D squared-length-weighted axial position
histogram (short dots contribute uniformly in angle) and 212D soft relation
histogram of pair displacements, axial difference and length ratios.
The mixed profile weights original .60, long axes .25, relations .15.
Diverse allocation: old half, axis quarter, relation eighth, mixed eighth,
duplicate slack filled from old ranking. Candidate union membership
is measured separately from final recognition.

Coalescence is recognition-only; observed vector/physical trajectory
hypotheses, reconstruction, pressure and synthetic speed stay separate.
Per-ROI existing vector/sample/work limits still apply. The new cache is
version and archive-SHA checked. Neither coarse candidate recovery nor
these small benchmarks justify adopting the experimental default.
