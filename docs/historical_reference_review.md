# Optional historical image reference review
Build a labelled reference bank explicitly from a manifest of observed image
regions (paths resolved relative to the manifest):
```json
{"polarity":"dark-ink","records":[
 {"image":"example.png","box":[10,20,55,80],"label":"あ","reference_id":"page1/a"}
]}
```
```sh
python -m handstroke.historical_reference refs.json historical_reference.npz
handstroke page.png --boxes boxes.json --historical-reference-bank historical_reference.npz
```
The bank contains only labelled derived geometry arrays, not invented strokes,
with bounded count, non-pickle load, explicit source IDs and file SHA recorded
in the output. Preserve the reference sources' licences and provenance.

The review uses original observed ROI geometry: isotropic and bounded-aspect
affine normalizations, soft raster overlap, bidirectional skeleton Chamfer,
position-grid axis tangent histograms (axis direction pi-periodic; coherent
local support receives more weight than a short isotropic point), and an
aspect penalty. No label is supplied to inference. On extreme aspect ratios
affine is not applied; a true point-shaped skeleton remains evidence.
Candidate labels, reference IDs and distance components are returned separately.
Unknown labels may rank incorrectly; no confidence is calibrated. Do not
automatically consume these candidates as recognized characters, and do not
infer historical pen order from reference geometry. Existing source skeleton,
recognition and ordered reconstruction remain untouched; review-budget regions
remain unqueried. Closed-set reference coverage is incomplete.

On independent CODH same-manuscript pages (training references only from the
first six pages each), 516 of 698 exact labels were ranked first, 576 top5,
613 labels covered. The fixed 48 genuine held-out glyph comparison improved
from standard KanjiVG 4/48 and 7/48 to historical reference 31/48 and 31/48.
Excluding the same manuscript yielded only 90/698 top1 and 155/698 top5:
style generalization is unproven. Removing the axis-position term while
keeping every other score fixed gave 503/698 and 569/698. These measurements
use known annotation boxes; full page segmentation/recognition is distinct.

Example reference dataset: National Institute of Japanese Literature and
CODH, https://codh.rois.ac.jp/char-shape/book/200010454/ and
https://codh.rois.ac.jp/char-shape/book/200021763/ (CC BY-SA 4.0).
Reference arrays and source imagery are not stored in Git; users supply a
licensed bank or generate one from their own authorized source manifest.
