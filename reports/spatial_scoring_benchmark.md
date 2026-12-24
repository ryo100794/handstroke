# Spatial scoring benchmark (experimental)

Frozen ROIs were fixed before the scoring runs. Recognition used all KanjiVG
characters and each hypothesis's existing shortlist. Reference characters
were evaluated only after ranking. No label was inserted, no manual
character correction was applied. This is not a representative accuracy
estimate and the production scoring default is unchanged.

Data:
* Six bold and 11/39 automatically segmented prior output boxes from
  高橋遂堂『楷書千字文』(1885; NDL public-domain scan
  https://doi.org/10.11501/853376) and 上原椿邱『楷書千字文』(1892;
  https://doi.org/10.11501/853375). This is a fixed 56-output regression
  on the prior page segmentation, not 56 independent known labels.
  Page references contain 6, 12, 48 characters.
* Separate 48 manually fixed character crops from Uehara 1892, known
  printed reference transcription; one dictionary OOV. This shares a
  manuscript with the 39-output prior page group and cannot be pooled
  as independent test data.
* Native writer Wacom stroke-animation final frames from Kanji alive
  (CC BY 4.0, https://github.com/kanjialive/kanji-data-media,
  published repository tree e1e24d39fc43e839948a8c7e99743b0994dedad5).
  First 20 characters were fixed for long/short and positional confusions,
  including 土 士 未 末 人 入. Next 20 were held out from the virtual-line
  fusion design; third 21 available frames were fixed before running the
  isolated-mark experiment (刃 not available). These are real digital pen
  images, not physical brush and not KanjiVG-rendered reference images.
  Each cohort is small and same-source; no generalization across writers
  or actual brush pressure can be inferred.
* Raw inputs, downloaded-source hashes, per-glyph rankings, timing/work
  counters, exact frozen boxes and CLI outputs are kept in private
  benchmark evidence rather than Git. `scripts/benchmark_spatial.py`
  reproduces the label-blind measurements from fixture files.

## Results

| Frozen input | Legacy Top1 / Top5 | Geometry | Geometry strong | Coalesced | Isolated |
|---|---:|---:|---:|---:|---:|
| Uehara known 48 | 11 / 16 | 14 / 21 | not run | 15 / 22 | 14 / 18 |
| Wacom first 20 | 19 / 20 | 16 / 19 | 14 / 19 | 18 / 20 | 19 / 20 |
| Wacom unseen 20 | 18 / 20 | not run | not run | 19 / 20 | 19 / 19 |
| Wacom marks 21 | 17 / 21 | not run | not run | 20 / 21 | 20 / 21 |

Wacom examples: 土/士 and 人/入 are correct in all tested profiles. 未 is
correct in legacy, becomes 朱 in one-to-one geometry, recovers to 未 after
virtual-support coalescing. 末 remains incorrect (legacy/coalesced 来;
one-to-one geometry 東). 犬 is demoted to 大 by coalescing but the isolated
mark restores 犬. These are useful regression diagnoses, not proof of
universal superiority.

| 56 fixed ROI regression (reference length) | Legacy edit distance | Geometry | Strong | Coalesced | Isolated |
|---|---:|---:|---:|---:|---:|
| Takahashi 6 | 2 | 1 | 1 | 1 | 1 |
| Takahashi 12 | 7 | 5 | 6 | 5 | 6 |
| Uehara 48 | 39 | 37 | 37 | 36 | 36 |
| Total (66 reference chars) | 48 | 43 | 44 | 42 | 43 |

The old ranking's top five score and label arrays exactly match all 56
previous records. The test deliberately holds segmentation fixed, so the 66
reference chars versus 56 proposed boxes must not be confused with
per-character accuracy. The Uehara image contains visible residual frame
ink and variable ink width, another reason not to overinterpret geometrical
scoring in isolation.

No profile is adopted as default. The coalesced variant is the most
promising on actual brush images (Top1 15/48, still poor), while isolated
marks improve the targeted Wacom case and regress Top5 in the other 20 and
on brush. Both should remain explicit diagnostic/user-selectable options.

## Retrieval, runtime and bounds

Dictionary: 6,623 chars, 2 variants per char, dense 576-dimensional features.
Wacom 61 reference characters are all in the existing coarse candidate union.
For known brush 48, only 34 occur in union, with 1 dictionary OOV (絜) and
13 dictionary-present misses. The best whole-dictionary coarse ranks of
these misses range 120–5,690; there is no way for the reranker to recover
them from the present shortlist. The next stage should improve coarse
features and remove residual frame artefacts, with new held-out brush data.

A comparable six-ROI single-thread command sequence on the same machine
(recorded alongside other work) gives median per-query wall seconds
0.694 legacy, 0.825 coalesced, 1.227 isolated; median rerank time
372.3 ms, 603.7 ms, 926.2 ms. This is diagnostic timing, not a normalized
performance claim. All ordinary benchmark ROIs completed without budget
review. The new 128 vectors/18M pair cells/1.8B cube-work gates remain
bounded independently of cache state; 32 MiB numerical-array cache limits
only the new prepared shapes.

Actual main CLI: the six Wacom characters composited at 180 px with fixed
source boxes produce legacy 土士来来人入, coalesced 土士未来人入; coalesced
automatic vector-DP also finds six boxes with these predictions. Final
isolated CLI yields 土士未束人入. All six original ink ROIs are covered
(17,946 pixels, none omitted). The four shared labels between legacy and
isolated have exactly identical final reconstruction, demonstrating
fixed-label reconstruction independence for these observed examples.
Large p13 remained a review (92,891 foreground pixels retained, 0 omitted,
no recognition label; no fabricated CER). The 70 unit tests pass.

Final cache-bounded deterministic work version was rerun for coalesced and
isolated on all 5 test collections (56+48+20+20+21 ROI each): all 330/330
top-50 label and exact numerical score arrays reproduced against the
preceding implementation. Ranking data are stored in the evidence package.
The observed maximum geometry cube-work was 430,243,319, below 1.8B cap.
