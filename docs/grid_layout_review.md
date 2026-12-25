# Optional grayscale grid and aligned-row hypotheses

Run the existing stroke CLI with
`--orientation vertical --polarity dark-ink --grid-layout-review`.
This adds source-coordinate candidate cells and tight boxes to the JSON.
It never selects the hypotheses for recognition or reconstruction. Existing
recognition, ordered paths, residual skeleton, relative pressure estimate,
and synthetic speed/time are unchanged.

The faint-grid method excludes a two-pixel neighborhood of the detected
strong ink from its grayscale ridge vote. A symmetric dark-ridge response
at ±3 pixels, local contrast >6 levels, valid-support fraction, prominence,
and repeated pitch are used to detect near-regular line families. It
requires evidence in both axes and compatible pitch, bounds pixels and
axis candidates, and reports unsupported input rather than inventing a
layout. Inferred grid positions are explicit hypotheses, not added ink.
The other method uses established dark ruled-column and text candidates,
strong top/bottom frame detections and a regular row-pitch prior. It chooses
per-column row cuts near the shared grid while penalizing foreground
adjacency and density. Terminal cells extend to the full source extent.

Both methods report exact disjoint source-ink assignment and residual
masks. A cut may split a real stroke; this is reported, not hidden. Dark
ruled pages also report text-candidate adjacency separately from full
source adjacency including rule/gloss and residual boundaries. Do not
interpret zero text-candidate adjacency as proof of no source stroke
crossings. A weak grid is not added to the ink mask or used to reconstruct.

Evaluation: the previously failed 48-cell Zhao Mengfu original manuscript
improved from 16 matched cells to 48 at IoU >= .5; 4 source boundary crossings
remain, all 25,487 foreground pixels assigned. Known dark ruled p6 improved
25/32 to 27/32, text-candidate adjacency 60 to 0, full source adjacency 920
(including vertical lines and unassigned strips). Its matched full-dictionary
top-1 recognition on the same candidate-text mask rose 5 to 10 of 32.
Prior p4/p5 retained 32/32 matched with text-candidate adjacency 18→6 and
44→1. Independent original Zhang Jizhi 60-cell page did NOT activate a
confident grid; its existing 53 matched cells remain. No universal detection
claim; the independent writer is an explicit nonactivation/negative result.
