# Optional slanted two-axis layout review

Use the existing stroke CLI with
`--orientation vertical --polarity dark-ink --slanted-grid-review`.
The additional result is a candidate geometry and source-ink ownership
review; it is not passed to recognition or ordered reconstruction. Source
coordinates and crop-local ink masks are retained, including residual
pixels. Candidate bounding rectangles may overlap due to shear, but
ownership masks are disjoint. A candidate never fills an empty pixel.

Compared with the prior grid review, bounded ridge votes use 17 slopes
in [-.065,.065] and a scale-relative pitch minimum (8px or 3% of the
short image side, whichever is larger). Fit score penalizes missing and
unused strong lines, reducing doubled-period aliases. Both grid families
must meet geometric support and compatible pitch gates. At most 64 peaks
per hypothesis and 256 cells per page; larger unsupported input fails
closed. The source grayscale only supplies line-location evidence.

A one-axis projection experiment was rejected because a held-out manuscript
with red seal impressions produced a false horizontal family and reduced
matched boxes from 26/41 to 3/41. It is NOT included in product recognition
or the optional product review. Independent unmodified natural manuscripts
Cai Xiang and Horyuji inventory did not activate the approved two-axis
method; existing results remain, no general accuracy improvement claimed.

Controlled tests: 144x144, 24px grid shifted by 4/8px and 12px grid shifted
by 8px, all detected; 12px plain grid no doubled 24px alias. Genuine
unruled control and vertical-only control rejected. Three integer row
shears of 0.028/+0.056/-0.056 on an actual, known Zhao Mengfu manuscript
retained all 25,487 source ink pixels and matched 48/48 frozen cell truths;
old faint-grid gate did not activate. On the +0.056 test, full-dictionary
provisional recognition on owned masks yielded 7/48 top1,15/48 top5 vs
the old projection's 0 matched (one budget review). These are controlled
transforms, not independent natural image success.

The optional review also inventories source graph nodes and edges crossing
proposed cell ownership, and unassigned source graph nodes. At most 250,000
source pixels for this audit, up to 200 explicit edge-coordinate pairs,
with total count and truncation. It does not establish true pen order or
claim that all observed geometry is correctly classified. For the known
Zhao source, 7,052 skeleton vertices, 7,076 edges, two edges cross cell
ownership and zero vertices are unassigned. Existing real-glyph ordered
and residual output stays unchanged; pen pressure and speed remain
relative/synthetic estimates, not measured original kinematics.
