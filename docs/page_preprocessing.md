# Closed-panel brush page preprocessing

The experimental option is conservative and separate from character search,
dictionary order, and the independent original-skeleton reconstruction.

1. Find connected background cavities bounded by foreground using 4/8
   connectivity. Require large extent, nonempty interior, multiple significant
   ink components with two projection separators and robust inner-edge fits.
2. Fit each side from the cavity's first/last background pixels; reject uneven
   contours, missing evidence, or low retained foreground coverage. Preserve
   detached interior components and compact exterior ancillary ink. Trim
   identified rim components, retaining penetrating internal observed ink and
   contact neighborhoods. Double-edge fragments require collective collinear
   support. Mark any frame/ink contact for review.
3. Optionally deskew a consistently tilted frame, accept only a nearly
   mass-preserving nearest-neighbor transformation, expose the inverse affine
   coordinate map.
4. For accepted frames only, propose low-ink valleys in merged text columns.
   Require evidence of repeated groups and width on both sides. Record
   alternative uncut projection ranges and crossing review. The segmenter
   validates that candidate line intervals cover every foreground pixel.
5. The unchanged recognizer and subsequent fixed-label reconstruction operate
   on working-image ink. The physical historical pen order, pressure, speed
   and timing are unobserved, and no dictionary label is supplied to search.

## Limits

- Closed printed teaching panels only; not generalized document layout
  recognition, open grids, negative rubbings, manuscript folds, mixed script,
  or frame-touching brush strokes. An ambiguous page stays unchanged.
- Multiple text components may still be merged within a line. A false valley
  can split crossing ink into adjoining boxes; crossing-review is not proof
  of a correct division. In particular, faint connecting brush ink should be
  inspected before treating output as a faithful pen trajectory.
- Deskew is optional and does not characterize source pressure; output
  geometry is on the working mask. Original raster and transform retained
  privately in verification evidence.
- Real 18th-century brush sample at the accessible 900×332-pixel resolution
  had substantial recognition failures; do not claim accurate recognition.
  See `reports/brush_page_benchmark.md`.
