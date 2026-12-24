# Deterministic glyph-review budget

A malformed or fused page must not exhaust hypothesis generation. This
guard applies before the retrieval query and at its expensive stages; it
does **not** claim character segmentation correctness or a wall-clock
deadline. Default limits (GlyphLimits):

- Source-working crop ≤180,000 pixels and foreground ≤32,000 pixels.
- Skeleton ≤2,400 vertices / 4,000 edges; junction cores ≤64, branches ≤160,
  total ports ≤256 and ports/core ≤12; estimated local options ≤50,000.
- Bounded retrieval configuration: at most 64 hypotheses (including baseline),
  512 coarse shortlist, 256 per-hypothesis shortlist and 256 returned labels.
- Retrace generation counts anchors before traversal (12,000), charges an
  estimated traversal work quantity (18,000,000), counts materialized path
  nodes before construction (6,000,000), and limits generated detour variants
  (3,000). It aborts the candidate rather than silently score a truncated
  selection. Core-indexed endpoints preserve the old main→branch→direction→
  anchor order. Counts are deterministic; measured duration remains separate.
- Vectorized point samples ≤1,500/hypothesis and 30,000 total. Each dictionary
  distance-matrix product is charged before allocation (180,000,000 total
  matrix cells). Accepted candidates retain the original score and order.

This protects glyph retrieval; subsequent CLI ink lookup and fixed-label
reconstruction are not invoked for rejected regions. There is no aspect-only
rejection, and no claim all legitimate high-resolution glyphs will fit.
Very large images may still cost time in image loading, mask extraction,
page segmentation and in the sum of many separately accepted candidates.
The limit is per candidate, not a process-wide memory/time guarantee.
Legacy diagnostic engines other than the guarded production/retrace CLI are
not part of this acceptance. Source threshold failure is not a budget result.

## JSON semantics

- status: review_budget means no recognition query completed; candidates
  and hypotheses are empty and recognized_character, recognition_score
  are null. review.stage, reason, observed, limit, graph_stats and
  work_counters expose the precise stopping condition.
- bbox_px is the actual trimmed working ROI. requested_bbox_px is
  the user's input explicit box when supplied. source_bbox_px encloses
  the affine-transformed working-ROI pixel edges; source_quad_edge_px
  holds the actual four transformed corners before enclosing/clipping.
- review.mask_packbits_base64 is row-major boolean foreground packed
  MSB-first with trailing pad bits. Decode to height*width, then reshape.
  Digest is SHA-256 of ASCII "height,width;" followed by packed raw bytes.
  source_review_mask contains the original thresholded source ROI packbits
  and digest, or explicit same_as_working_mask: true plus matching digest
  when source and working masks are identical.
- DP replaces neither an unsafe merge nor an unresolved singleton with a
  guessed score. An unsafe merged option is diagnostic only. An unresolved
  singleton remains in the partition; minimizing unresolved foreground
  precedes the existing recognized-only cost. The label is null and
  recognition score is null (not a zero-distance match).
- coverage measures the union of observed **working** foreground pixels
  inside output ROIs; query_completed_ink_pixels is retrieval completion,
  not character correctness or historical stroke coverage.
- --polarity auto retains the old perimeter logic. Explicit dark-ink
  or light-ink selects observed source polarity before recognition and does
  not change the template search. This is useful for gray paper, where
  auto may fail with excess foreground.

The user may retain unresolved masks and specify appropriate smaller
regions or improve upstream segmentation. Do not compute CER as if an
unrecognized complete page were a character prediction.
