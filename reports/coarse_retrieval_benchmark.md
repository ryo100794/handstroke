# Coarse retrieval reconstruction and verified input recovery

The prior temporary volume was lost. This is a new artifact, not claimed
byte-identical to the prior JP11 ZIP. The earlier spatial-scoring package was
reacquired via Library, its SHA256 matched, and its fixed 48 raw glyph
crops and labels restored. Git base 80843a60c976ad1f696719fb391728f48866b42a
was verified against all 48 Git blob hashes. The public KanjiVG release
r20260714 archive and both original vector/aspect feature indexes rebuilt
with exact SHA256 match against prior saved hashes.

Source: Uehara Tsubakikyū 1892 楷書千字文 (NDL public-domain reproduction
https://doi.org/10.11501/853375); fixed 48 prior character ROIs.
A 13-class dictionary-covered miss diagnostic was rerun from the restored
source: all 13/13 mixture, isotropic and aspect best rank values before/after
border removal, ink counts and removed counts matched the earlier executed
comparison exactly. Each of 21 graph hypotheses is preserved in the
new diagnostic JSON. Ground truth is only used after prediction for rank
analysis and template overlay. No historical pen pressure or speed
measurements are claimed.

Additional source: 東吉貞 楷書千字文 1887, NDL public domain
https://doi.org/10.11501/853373 R0000005 (1200×914, resized 900×686 in the
original fixed geometry); 12 fixed box rectangles and light ink,
reacquired for rerun. Some strokes touch box edges and residual adjacent
ink remains; this is a fixed ROI test rather than perfect segmentation.

## Verified rerun results

| Corpus | Retrieval | First correct | Top5 | Candidate union |
|---|---|---:|---:|---:|
| Uehara 48, restored prior result before cleaning | old | 15 | 22 | 34 |
| Uehara 48, cleaned | old | 17 | 25 | 37 |
| Uehara 48, cleaned | expanded | 17 | 25 | 38 |
| Uehara 48, cleaned | relational | 17 | 25 | 35 |
| Uehara 48, cleaned | diverse | 17 | 25 | 38 |
| Tō 12 independent fixed page | old | 5 | 6 | 8 |
| Tō 12 independent fixed page | expanded | 5 | 6 | 8 |
| Tō 12 independent fixed page | relational | 5 | 6 | 8 |
| Tō 12 independent fixed page | diverse | 5 | 6 | 10 |

All eight new runs reproduce the earlier aggregate numbers; independent
12-character first-candidate sequence is also identical to earlier figures.
Diverse retrieves 收 and 閏 without raising first-choice accuracy, and
simple mixture does not improve coarse recall. No change of production
default is justified. On the existing manuscript, detached frame removal
improves the first correct count 15→17. Reconstruction remains independent.
All 80 unit tests passed after restoring the pinned public test dictionaries.
The current final artifact is a new run and new ZIP, not an assertion of
original JP11 ZIP bytes. Prior benchmark raw data are explicitly separate
from newly rerun data. See private figures/JSON and source hashes.
