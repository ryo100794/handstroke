# Unassigned observed geometry

The ordered reconstruction remains separate from recognition. Its existing
`strokes`, status, scores and coverage remain unchanged. A reconstruction
now also returns:

* `unassigned_paths`: deterministic undirected walks of all observed edges not
  used by the ordered hypothesis, plus isolated unused vertices. These are not
  claimed pen strokes: stroke index, direction, order, speed and time are unknown.
* `unassigned_ink_components`: cleaned-mask components with no surviving
  skeleton pixel. Their source-working-coordinate pixels remain available for
  review; they are not claimed ink strokes.
* `geometry_evidence`: original skeleton vertex and edge counts, assigned
  and unassigned counts, combined coverage and repeated **ordered** edges.

The residual walks partition remaining edges exactly once, never connecting
disjoint observed components. No duration/direction inference is made for
them. Existing pressure estimates remain relative to observed width.
Combined skeleton coverage is **not** raw-image coverage or correct pen order.
The original image preprocessing and noise filtering are unchanged.
Repeat counts do not establish true pen retracing.

Validation: synthetic forks, cycles, isolated vertices and lost tiny
components; 12 fixed brush ROIs retained all 9,467 vertices and 9,329 edges
while preserving every prior ordered result. Full-dictionary default CLI
before/after confirmed equal rankings, prior ordered data and ink coverage
on one actual brush glyph. See the separately retained private test artifacts.
