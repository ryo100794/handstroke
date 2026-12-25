# Optional ruled-page layout review

Use the existing command with `--orientation vertical --ruled-layout-review`
to record candidate character boxes and disjoint text, rule, gloss, and review
pixel masks in source coordinates. The dark-ink preprocessing mask is
partitioned exactly; no pixel is invented or silently dropped. The masks are
review candidates, not semantic ground truth. Rule/gloss candidates can
contain genuine ink from a character, and row cuts can cross strokes.
Recognition, candidate ranking, stroke order, and reconstruction are unchanged;
the candidate boxes are **not** substituted for production recognition.

The detector uses bounded straight-line voting over 29 small slope hypotheses,
checks repeated vertical pitch, and uses central row projection and marginal
component size to propose separation. It uses no character labels. Unruled
or unsupported pages use the existing projection; very large images report
a bounded review rather than trying all slopes at full size.

Evaluation (IoU >= 0.5, one-to-one assignment, independent fixed annotated
boxes): a ruled development page 0/12 to 12/12, a second ruled page 0/32 to
32/32, and a sealed third ruled page 0/32 to 32/32. The last page generated
36 boxes, including four unmatched boxes, and 44 source text adjacent pixel
pairs at row cuts. Its candidate-text-mask exploratory recognition scored
13/32 top-1 and 18/32 top-5, compared to 3/32 and 8/32 for manually positioned
old-mask boxes. This does not establish true stroke-classification accuracy.
On 48 fresh non-overlapping original-ink characters from a manuscript by
Konoe Iehiro, the detector used unchanged fallback (48/48 matched).
The default full-dictionary 56-record top-50 rankings and scores were exactly
unchanged; 93 unit tests passed, and reconstruction of 12 fixed real glyphs
was identical. This is a review aid, not an automatic replacement.

## Short terminal strip review

The optional JSON additionally reports `edge_row_review_indices` for boxes
in a top or bottom row strip shorter than 45% of the interior median row
height. All boxes and all pixel classes remain intact. A clipped genuine
glyph may also receive this flag; it must not be considered background or
discarded. In a known ruled page this flagged four unmatched boxes
(32/36 to 32/32 matched if a reviewer sets those aside), another known page
flagged none, and a fresh ruled page flagged three unmatched boxes
(25/35 to 25/32 matched). Recall was unchanged in each test.
The fresh page still missed seven of 32 glyphs. A separate actual 14th-century
brush manuscript by Zhao Mengfu (48 fixed cells, fine pale grid) took
unruled fallback and matched only 16/48 because several columns merged.
No general recognition-quality gain is claimed. The existing full pixel
partition, source-coordinate boxes, recognition and trajectory outputs
are unchanged.
