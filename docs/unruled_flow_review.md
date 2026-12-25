# Optional unruled vertical flow review

The `--unruled-flow-review` option is an evidence-only layout proposal.
It accepts explicit dark-ink vertical input, skips confidently ruled pages,
and preserves all observed source ink in disjoint assigned and unassigned
masks. Local grayscale background contrast and long scan-edge components
are used for boundary voting only. Weak contrast outside the original source
mask is stored separately, never promoted into recognition or a trajectory.

Column scale derives from connected-component widths rather than the heights
of long connected handwriting. The review proposes two alternatives using
the same working ink: variable-length dynamic programming (height/ink/gap
and foreground contact costs), and contiguous projection runs with short gap
joining. It returns explicit cell ownership, connected-component split counts,
crossing foreground adjacencies and per-source skeleton evidence where
within the existing graph budget. Full-page skeletons over that budget are
not claimed computed. No candidate cut implies a historical pen-lift.

On six previously unused historical manuscript pages from CODH, the earlier
density boundaries matched 160 of 710 known annotation boxes; the flow
proposal matched 396, and connected-run proposal 238 at IoU >= .5 one-to-one.
The cooking manuscript has unannotated diagrams and handwriting, and its
annotation precision fell from 78/140 to 120/321; one page slightly regressed
in matched boxes. On 24 separately fixed annotations, recognition was still
poor even with the given correct character boxes (Top1 1, Top5 4). Thus this
is not an OCR accuracy improvement claim or a replacement for the default
segmentation. All categories and cuts remain reviewable evidence only.

CODH sources: National Institute of Japanese Literature and CODH,
https://codh.rois.ac.jp/char-shape/book/200010454/ and
https://codh.rois.ac.jp/char-shape/book/200021763/ (CC BY-SA 4.0).
Evaluation images are not stored in Git. 
