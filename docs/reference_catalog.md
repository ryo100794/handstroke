# Reference catalogue (explicit review)
A historical shape bank may be expanded with independently labelled examples
from other pages or writers. It remains separate from the default search
index and fixed-label KanjiVG stroke-order reconstruction. Do not train on
an evaluation page or silently assign a normalized modern label to a historical
variant. Keep the source IDs and the original labels.

Merge disjoint reference banks (duplicate reference IDs are rejected):
```sh
python -m handstroke.reference_catalog merged.npz historical.npz more_examples.npz
```
The old `historical_reference` manifest builder creates each bank. The optional
nearest evidence review preserves the same hybrid ranking/distance formula
and reports distinct supporting reference pages, not an inflated sample vote.
Each distinct page is the portion of a reference ID before the first slash.
For a specific writing domain, explicitly select the corresponding bank;
a brush catalogue with insufficient label coverage cannot recognize arbitrary
brush text reliably.

```sh
python -m handstroke.stroke IMAGE --historical-reference-bank merged.npz \
  --reference-catalog-order nearest
```

For explicit boxes only, an optional calibration JSON can contain
`reference_bank_sha256`, `order: "nearest"`, `context: "explicit_roi"`,
and `gate` with finite `max_distance`, `min_margin`, `min_pages` (1 or 2),
and `eligible`. A mismatching fingerprint, order or context is rejected.
Development-only calibration constrains annotation precision and unknown-label
false acceptance. Passing this review gate does **not** establish a label,
and it is never used to reconstruct strokes. Do not reuse explicit-crop
calibration for automatic page candidates.

## Independent test
Historical reference bank: 1,310 examples / 160 labels expanded with
previously annotated development pages to 2,652 examples / 234 labels.
Development-only (773 characters): oracle top1/top5 529/604 -> 635/704;
fixed page boundaries top1/top5 280/341 -> 337/398.
On three newly frozen unseen pages of a historical cookbook (305 annotations),
oracle top1/top5 133/170 -> 195/221, unavailable labels 96 -> 36.
Holding boundaries unchanged, page top1/top5 80/98 -> 104/126.
Reference-assisted resegmentation gave 107/128 and boundary IoU>=.5
216 -> 219. The source partition preserved 336,283 foreground pixels,
177,672 assigned and 158,611 explicitly unassigned. There is no auto-label
confirmation. Cross-manuscript references alone gave 41/73 oracle and
17/33 page candidates. Test oracle confidence-pass subset 134/151 correct,
unknown 1/36 passed; page confidence-pass subset only 62/83 correct, below
the development target; the page output gate therefore remains closed.

An independent different-writer original brush sample (museum catalogue
TB-1279), 29 visually transcribed non-provisional glyphs, gave oracle
top1/top5 2/2 (old historical), 3/4 (mixed), 1/2 (103 observed brush
examples, 98 labels; 26/29 unavailable), versus 1/7 standard KanjiVG.
Page 25/29 boundary matches and one top1 remained unchanged for the
different-writer brush bank. No general kaisho recognition improvement is
claimed. No candidate is a reconstructed stroke order or observed pressure.
Consensus ranking and wide-seam split penalties did not meet the combined
held-out acceptance criteria; they were retained as private experiments,
not enabled in production.
