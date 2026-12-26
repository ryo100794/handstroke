# Margin ink and component intervals: review only

`--glyph-ownership-review` supplies an immutable thresholded source crop
before the old minimum-three-pixel component filter. For supplied boxes, the
requested window is used, rather than the recognizer's tightened box. The
original mask is always a candidate. Border-connected *detached components*
that are narrow in the margin direction, small in total area and separated
from the rest can form alternative ownership masks. All original ink is
partitioned exactly into proposed glyph and other-or-uncertain. No new
edges, joins, ink or confirmed unrelated strokes are created.

`--glyph-ownership-rank-review` also evaluates the original and alternative
masks using the same legacy minimum-three-pixel component filter, tight box
and existing vector recognizer. Ranking distance is the top vector score
plus 0.25 times the uncertain-pixel fraction; this is a diagnostic trade-off,
not a learned probability or an automatic acceptance threshold. True glyph
labels are never passed to candidate generation or scoring. Even a visually
credible separated dot can be part of the glyph, and faint or connected
neighboring strokes cannot always be separated. A budget-rejected candidate
cannot be a recognized winner. The original CLI recognition, matched
dictionary stroke order, and optional brush contact result are unchanged.

`--component-interval-review` is a separate isolated-line diagnostic. It
groups overlapping projections of connected-component bounding intervals
along the specified writing axis, without unconditionally merging adjacent
half-open ranges. This may split two disconnected neighboring glyphs that
have no empty projection row/column. It never cuts a connected component.
Nonoverlapping components can also be separate strokes of the same character,
so the boxes are proposals, not automatically recognized glyph boundaries.
Original ink and all candidate cell masks are retained. On a multi-line page,
first isolate a line; this option does not automatically extract lines.

All three options require preprocess none so source-coordinate masks remain
unambiguous. No default recognition or writing-order behavior is modified.
See source/result box metadata and review flags, and preserve the raw source
when deciding whether a candidate was truly foreign ink.
