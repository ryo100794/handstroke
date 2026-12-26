# Static pen and brush contact review

The legacy recognizer and dictionary-ordered reconstruction remain untouched.
`handstroke input.png --contact-mode brush --preprocess none` adds a structured
review to each existing glyph crop **using the existing matched dictionary stroke sequence and direction**. Each stroke fragment is fitted along exactly its original observed points; reverse and freely paired paths are prohibited in this ordered simulation. Rendering restarts at every observed fragment boundary; a historical pen lift is not confirmed, since an observed gap may be dry or skipped deposition, and unmatched strokes and geometry remain visible. `pen` adds a circular-sweep alternative;
`auto` reports all four models without deciding the writing instrument.
Without the option the old JSON fields are unchanged.

The four models are circular EDT (disk), symmetric ellipse, asymmetric teardrop
with a rounded front and tapered tail, and the same footprint with arclength
orientation relaxation. Candidate positions are the exact observed skeleton
pixels, never points of a simulated gap. A separate footprint center can shift
relative to the path; it is not an observed pen-tip coordinate. Orientation
relaxation is alpha = 1 - exp(-ds/lambda). Fixed phase hypotheses compare
observed width, initial/turn press with pull, and a taper/flick. The model uses
the observed distance-transform radius and compares local silhouette residuals,
phase, scale, axis offset and center displacement (both directions only in separate unordered diagnostic). Signed
normal-side boundary widths are measured from the source mask. The ordered review does not rank directions or routes; it fits contact
parameters only along the already matched dictionary-guided motion. The
separate `--contact-geometry-review` option compares freely ranked graph
partitions purely as diagnostic geometry; it never drives writing playback.
That diagnostic uses 90% union IoU and 10% mean local per-path IoU and
up to five graph partitions, each retaining every undirected edge exactly
once. Ink ownership at crossings remains unresolved. The ordered review
retains existing repeated edges and gaps as diagnostics; it does not claim
that the pre-existing dictionary matching was historically correct.

Per-point JSON includes source graph position, separate estimated contact center,
arc fraction, contact radius/front/tail, contact orientation and tangent angle,
fitted orientation offset and center displacement, signed observed normal
boundary widths, relative load proxy and playback-speed/time fraction prior, phase candidate,
and uncalibrated confidence. Measured force, speed, time, shaft tilt and
shaft azimuth are explicitly null. Neither static shape nor fitted phase
identifies historical time, force, pen shaft or direction. In the separate unordered diagnostic reverse ambiguity is
reported under a margin of 0.025 local IoU; route ambiguity under 0.015 combined
score. Even high scores are conditional on the modeled alternatives.

The exact source mask, complete graph and alternate vertex partitions, selected
paths, predicted mask, unexplained source mask and excess prediction mask
are returned separately. In dry brush gaps or crossings predicted ink can
extend outside observed ink but is never added to the graph or source mask.
No automatic recognition, writing sequence or historical-order selection is
changed. Review budgets limit crop to 100,000 pixels, graph to 1,800 vertices
and partitions to five by default (unordered); the ordered branch caps matched points at 12,000. Oversize input is returned as review-only
with retained mask evidence, not a recognition result. Model is exploratory:
higher silhouette fit does not establish a correct pen-down stroke, force,
speed or direction.

Physical model motivation (not calibration):
- Joetsu University of Education, 毛筆の機能, 2015:
  https://www.shosha.kokugo.juen.ac.jp/oshiki/ronbun/2015_0301_MouhitsuKinoToMagnetGakushuYougu.pdf
- Chu and Tai, brush-paper interaction:
  https://cse.hkust.edu.hk/VCB/CGA%20Brush%202004.pdf
- 毛筆書字運動の複合的データ収集システム:
  https://www.jstage.jst.go.jp/article/jacse/23/0/23_31/_pdf/-char/ja
- Actual temporal signals require time-resolved observation:
  https://www.ijcai.org/proceedings/2018/146

## Stop / interrupted ink
The terminal `stop_press` hypothesis expands contact width and slows the
relative playback near the end, distinct from `taper` (flick/sweep) and
observed-width-only candidates. Initial press and terminal stop/taper
are only available at the dictionary guide's respective beginning/end,
not every broken fragment. These envelopes are candidate priors, not
laws: observed thin endings may select a different model, and a selected
stop phase need not make the absolute radius larger than an earlier
naturally wider part of the line.

A same-guide gap is an **unknown contact state**, never automatically a
historical lift. Each gap reports endpoint distance, local tangent
alignment and available fragment extent. A separately dashed latent
Hermite trajectory is offered for locally aligned endpoints, with
additional weaker geometry-only alternatives if one tangent is missing
or a gap is relatively long. Such a curve is explicitly non-observed,
never added to the observed graph, predicted ink, or IoU.
Optional original grayscale records the local darkening of blank
candidate samples relative to nearby paper. It is contrast evidence,
not an assertion of dry-bristle ink. Fast motion, low ink, split bristles
and physical lift all remain possible. The current model deliberately
does not infer a unique speed, ink quantity or pressure from a gap.

## Horizontal gesture prior: independent entry, pull and lift
The explicit brush contact mode now models horizontal-opening guides using
KanjiVG stroke-type evidence and matched start geometry; a horizontal terminal
gesture is restricted to pure horizontal `㇐`-family guides whose observed
matched terminal direction is rightward. Horizontal folds get entry only,
not an inappropriate horizontal termination. Ambiguous stroke types are
not coerced to horizontal. If calling the review API without a dictionary
archive, the geometric eligibility is marked provisional. Pen/ellipse
comparison, original recognition, original ordered path and gap assignment
remain the previous model.

The user-specified **paper-plane top-left to bottom-right diagonal entry**
is independent of the physical z-lowering prior and the observed pull
direction. Simulated contact is ramped from hover to first contact and press;
footprint long-axis polarity and width are fitted within a bounded family.
The contact rotates via arclength relaxation toward the existing rightward
pull. A separate lagged bristle-motion proxy follows the root-position proxy;
it is not the tapered footprint extremity. The contact center, tapered
extremity, root, bristle follower and observed centerline are separate.
For a horizontal terminal, virtual contact returns to an upper-left
prepare position, forms a smaller diagonal end footprint, then releases in
the opposite direction while z rises. The final elevated frame deposits no
ink. This is a user-supplied motion hypothesis, not a verified physical law;
the previous aligned and downward-only alternatives are retained with their
shape IoUs, including when the newly specified gesture fits less well.

The output contains `simulated_entry_frames` and `simulated_terminal_frames`
with null observed position and explicit non-observed status. The original
matched points and graph edges are never replaced or extended by these frames.
Every simulated gesture state contains relative virtual time fraction, root
speed/load/z priors, separate footprint orientation and positions. Physical
force, z/shaft tilt, speed, historical time and contact are not observed.
Virtual predicted ink, source overlap, missing and excess remain separately
accounted. Within-guide gap hypotheses and unassigned geometry are unchanged.
The bounded fit retains score summaries and a single best full candidate,
not all candidate rasters in memory. A downward-only family and legacy aligned
baseline are scored independently; the diagonal prior is explicitly chosen
by user's brush motion specification, not as an automatic historical or
silhouette classification.
