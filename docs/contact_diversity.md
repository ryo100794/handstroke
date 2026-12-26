# Diverse handwriting contact-model benchmark

Run `scripts/benchmark_contact_diversity.py` with a fixed manifest of manually
segmented glyph crops, matching thresholded masks and index files. Each record
has a unique decimal id, source group, reference label, image/mask relative
paths, and explicit pen/brush mode. Freeze labels and crop geometry before
recognition. Keep the original photographs out of the repository.

The script invokes the regular handstroke CLI without the reference label
and stores its full output. Separately it reconstructs the reference label
using the unchanged dictionary-ordered geometry and runs the requested contact
model. These are different measurements: an oracle-label trace is not
recognition success. Unknown dictionary templates retain the unordered observed
geometry. The source mask and graph are not modified by the contact model.
Each fixed result includes geometry coverage, duplicated paths, gaps, and
contact-model observations rather than invented strokes. Model pressure,
speed, axis and contact-time values are relative priors, not historical
measurements.

A typical command (with private paths):
```
PYTHONPATH=src python scripts/benchmark_contact_diversity.py manifest.json \
  --sources samples --output results --archive kanjivg.zip \
  --index vector_index.npz --aspect aspect_features.npz \
  --ink-index ink_index.npz --geometry-index geometry_features.npz
```

Do not use this score as full-page segmentation accuracy. For poor OCR
results on fixed known crops, first report crop contamination, source ink
quality, dictionary coverage and shape ranking independently. Do not tune
on the same held-out images and call the repeated result independent.
