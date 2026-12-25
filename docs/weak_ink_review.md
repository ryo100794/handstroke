# Optional weak-ink review

Run the existing HandStroke command with `--weak-ink-review` to record
observed low-contrast candidates without changing the recognition mask,
rankings, ordered paths, or unassigned skeleton evidence.

The unchanged threshold and cleaned-mask components are used as seeds.
A relaxed threshold (+35 grayscale levels, capped at 255) and minimum local
contrast (25 levels; local light-background window 15 pixels) limit evidence.
Eight-connected propagation distinguishes weak candidate pixels connected
to retained ink from isolated weak candidates. Removed strong-threshold
components are also separately recorded. Nothing is filled through blank
pixels. These are review classes, not semantic stroke labels, and never
enter recognition or reconstruction. Masks are bitpacked, hashed, expressed
in original source pixel coordinates, and independent of later page cleanup.
Above four million source pixels the optional review reports a bounded
review status rather than truncating evidence silently.

The independent 24×16 test has 11 strong pixels, 5 connected weak pixels,
4 isolated weak pixels, no invented background. On two real brush glyphs
a blinded visual sample showed connected weak evidence was mostly
anti-aliased stroke edges (21/24 likely ink, 2 uncertain, 1 likely speckle);
isolated weak evidence was mostly paper speckle (23/24 likely speckle,
1 uncertain). This supports review-only display, not automatically
promoting either class to hard ink, and does not establish recovery of an
independent faint pen stroke in a real manuscript. Existing preprocessing
and recognition remain the defaults. The full-dictionary actual CLI
before/after and with review enabled retained all prior ordered output and
candidate rankings for the fixed example.
