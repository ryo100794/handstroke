# Position, angle and relative layout (experimental)
	
The production default remains `--scoring legacy`. New profiles are selectable
with the same CLI: `handstroke input.png --scoring geometry_coalesced`.
They are experimental; the small frozen benchmark does not establish a
population-wide gain. No test labels enter the search or the reconstruction.

### Retrieval

Every observed hypothesis, including continued and split intersection cases,
keeps the existing 8×8×8 soft axial-direction histogram and occupancy.
Length-weighted samples contribute to the histogram; cosine similarity combines
original/aspect-normalized features 0.6/0.4. Each hypothesis uses its own
shortlist (128 baseline, 40 others by default); the union and best rank are
measured separately from reranking. No stroke order is read for scoring. A
shortlist miss cannot be corrected by the new reranker.

### Fine scoring

The old dictionary score is 0.75 times cosine distance + 0.25 times bounded
bidirectional point distance; grouping and hypothesis geometry retain their
small 0.025 priors. New profiles use length-aware vector correspondences:

* Each vector has center, endpoints, arc length and chord axis. Translations and
  isotropic scale are normalized; directions are not rotation-invariant.
* Pair cost = 0.55 bounded center distance + 0.30 bounded axial angle cost +
  0.15 bounded length difference, weighted by mean normalized vector mass.
  Angle cost is min(chord lengths) × |sin(Δθ)|, with reliability ramp from
  0 at length 0.035 to full at 0.070. Thus equal angles on long lines have
  larger physical error, 180° reversal has zero angle error, and short dots
  have no artificial angle. Minimum mass 0.045 retains short features.
* Hungarian assignment includes dummy unmatched vectors. Each matched pair
  of vectors additionally compares signed center displacement (0.55), length
  ratio (0.20), soft interior crossing (0.15) and soft contact (0.10).
  Unmatched mass contributes to the relative cost; no hard binary crossing
  constraint is imposed.
* `geometry_coalesced` scores virtual collinear supports **only for
  recognition**: lexical canonical order; axis difference ≤12°, support-line
  offset ≤0.025 (both normals), endpoint distance ≤0.055, chord≥0.035.
  Crossing axes and short points remain separate; no physical path or pen
  order is rewritten. No assumption that all nearby strokes are one stroke.
* `geometry_isolated` adds a separate positional penalty for short detached
  marks using their nearest support on the entire opposing glyph. This is
  useful when a dot would have low mass or be matched to an unrelated line.

| profile | cosine | point | local | relative | isolated |
|---|---:|---:|---:|---:|---:|
| legacy | .75 | .25 | 0 | 0 | 0 |
| geometry | .50 | .20 | .22 | .08 | 0 |
| geometry_strong | .35 | .15 | .35 | .15 | 0 |
| geometry_coalesced | .50 | .20 | .22 | .08 | 0 |
| geometry_isolated | .45 | .20 | .22 | .08 | .05 |

The local/relative bounds are empirical normalizing scales (not probabilistic
confidence). New rank scores cannot be compared numerically to old scores as
calibrated confidence. The coarse search is intentionally held fixed in this
experiment. Future index improvements must be tested separately.

### Computational limits

The existing graph, retrace and sampled-point guards are kept. Additional
limits: 128 vectors per representation; 18M aggregate geometry pair-cell
work; 1.8B aggregate assignment/fusion cube-work per ROI (conservative O(n³)
scale, not actual instruction count). Each candidate is charged even on
cache hit. Prepared shape matrices use a 32 MiB numeric-array-byte FIFO
cache (not process RSS). A budget overflow returns the existing review
record/mask, no fake character. Assignment is O((m+n)^3); relation and
isolated support comparison O(mn+m²+n²); coalescing worst O(n³).
No whole-page elapsed-time guarantee follows from a per-ROI limit.

### Stroke reconstruction and reproducibility

The ranking function ignores vector group IDs for new geometry terms; old
small grouping prior remains for continuity hypotheses. The reconstructed
historical stroke order is inferred separately after the character is
selected, and the geometry-only fusion cannot modify observed ink or
stored paths. Pressure is relative to observed width, speed/time synthetic.

Run `python -m unittest discover -s tests` for shape invariance, fusion,
short mark, work limit and cache repeatability tests. See the benchmark
script `scripts/benchmark_spatial.py`; fixture JSON supplies raw images or
frozen binary masks and bounding boxes. Ground-truth labels are used only
after the query to record coarse rank and accuracy, and are never given to
the classifier. A separate independent test collection is needed before
changing the default.
