# Optional continuous geometry review
Add `--continuous-geometry-review` to the existing stroke CLI, with
`--preprocess none` so source coordinates are unchanged. The default
recognition and dictionary-based ordered reconstruction are unchanged.
For each processed glyph, this review returns the exact source mask and
undirected observed skeleton paths, with source pixel coordinates. Paths are
not historical pen strokes, pen order, direction, pressure, or timing.

At a graph branch, trace each arm for at most five adjacent skeleton edges.
Pair near-collinear incoming/outgoing arms only if the best axis continuation
is sufficiently straight and separated from competing pairings. Ambiguous
joins remain separate. Traverse the resulting graph with every original
undirected edge appearing exactly once; disconnected ink is not connected
artificially. Retain the source mask and tiny thresholded components without
skeleton points. A review budget returns unprocessed source evidence.
This option does not turn masks outside the current glyph ROI into recognised
strokes.

## Actual original brush samples
Two publicly licensed IIIF photographs from National Palace Museum Taipei:
Wen Zhengming, item 17583 (frame 915330, 1542 regular-script section), and Dong
Qichang, item 2586 (frame 522016, handwritten imitation of Ouyang Xun, not a
rubbing). 35 opening body positions per writer were fixed before any inference.
32 exact common labels, two separately adjudicated historical variants
(徃/往, 龝/秋), one disputed museum transcription (呂/召) kept as geometry only.
The guide cells were visually annotated, not automatically segmented.
Across the 70 cells the thresholded foreground is 42,337 pixels, with
36,056 main-ink candidate pixels and 6,281 separated guide/seal/margin
review pixels. These are not authoritative main-ink pixel truth.
The source photographs and all raw/margin/main masks remain available.

On the main candidate masks, label-free extraction preserves 13,012
vertices and 12,795 distinct skeleton edges with no repeated edge.
487 geometric junction continuations reduce degree-two-terminated
fragments from 1,363 to 877 paths. Every continuation is a candidate
rather than a proven single physical stroke.

A separate fixed-label KanjiVG test on 66 glyphs (two 歲 unavailable in the
raw dictionary, two disputed labels withheld) returned 596 supported /
630 dictionary paths, 468 single fragments, 128 split paths and 34 missing,
149 explicit gaps. Assigned vertices 9,589/12,324 and edges 9,180/12,121;
unassigned geometry completes the exact graph. Direction fit to dictionary
guides 447 forward, 2 reverse, 19 ambiguous, 162 not assessable. There were
1,773 distinct reused ordered edges and 2,418 extra traversals; therefore
the fact that paths cover observed ink does not prove correct stroke order.
A local-detour rejection experiment reduced duplicate extra traversals on
54 held-out glyphs 1,834 -> 610 but single-fragment strokes decreased
392 -> 345 and assigned edges 7,361 -> 6,951. It was not enabled.

A separate 12-character ordered-coordinate Tomoe reference was rendered to
static masks: 47 known ordered paths, 40 single multi-point recovered paths,
37 geometrically compatible matches with the same independent stroke index
and forward direction (shape error <=0.15 of normalized glyph dimension).
No source timing or pressure is provided by Tomoe. This is a different
benchmark from photographed brush order, which cannot be directly observed.
