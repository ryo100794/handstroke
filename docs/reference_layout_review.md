# Reference-assisted layout review (opt-in)
This review proposes row boundaries for unruled manuscript columns. It does not
change the default recognizer, stroke-order reconstruction, or the source mask.

Use the same historical reference bank and its separately calibrated JSON:
```bash
python -m handstroke.stroke IMAGE --historical-reference-bank BANK.npz \
  --reference-layout-review --reference-layout-config CONFIG.json
```
The configuration must identify the exact bank by SHA-256. Calibration is
performed exclusively on development labels, never on the evaluated page.
The option adds a bounded review field to the existing CLI output. Its geometry
uses candidate row cuts around nominal boundaries, foreground seam contact,
cell pitch/blank area and a gated reference distance; a dynamic program selects
a coherent sequence of cuts. Long cells may have an additional local split.
Ruled/unsupported/budget-limited cases abstain. All source foreground pixels
within the input mask are retained, partitioned into assigned and unassigned
bitpacks, with original coordinates and checksums. Crossing-owner connected
components and foreground adjacencies are reported, not interpreted as pen lifts.

## Evidence and limits
On 1,342 prior annotations (development only), matched boundaries at IoU >= .5
increased 787 to 868 and raw end-to-end top-1 candidates 399 to 495. The
development-only shape-vote gate accepted 1,053 oracle crops with 899 correct.
No tested page-output confidence threshold achieved >=85% precision with 20
accepted candidates, so the page-output gate abstains on all labels.

On six newly frozen historical manuscript pages (773 annotated characters),
one-to-one boundary matches increased 437 to 484, raw end-to-end top-1 223 to
280 and top-5 284 to 341. Oracle truth-box results are 529/773 and 604/773.
Cross-book-only references gave oracle 88/155 and full-page 35/71 (counts,
top-1/top-5). Source mask 496,306 pixels = 336,559 assigned + 159,747
unassigned; connected components spanning owners increased 223 to 243,
while foreground adjacency across ownership decreased 3,855 to 3,818.
The separate original kaisho example (TB-1492) had 15/20 boundary matches
both approaches and zero raw end-to-end top-1; 19 certain manual annotations
gave reference oracle top-1 1 and standard KanjiVG oracle top-1 2.
Thus the improvement is specific to review of same-manuscript historical
forms, not an accuracy or brush-kaisho generalization claim.

All candidates are unconfirmed: neither source geometry nor reference label
alone establishes the writing order; no missing stroke is fabricated.
131 unit tests, previous 56 retrieval, 12 reconstruction, historical
reference retrieval on 1,342 annotations, six layout regression pages,
and explicit CLI before/after were checked without changing default results.
