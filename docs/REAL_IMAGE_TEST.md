# Actual handwritten image evaluation

The frozen recognition/trajectory algorithm was evaluated on two independent real-ink sources, with no tuning on either test:

- **Paper scan:** inoueMashuu, [hiragana-dataset](https://github.com/inoueMashuu/hiragana-dataset), commit `69241aed267dda1767fedc9e952f928a60c23815`. The author states the 1,000 images were cropped from scanned sheets of paper. Select original samples 0 and 13 for each of 50 kana classes (100 total), predetermined. The repository does not display an explicit redistribution license; the author's README describes testing use. Only evaluation code, SHA and derived numerical results are included here, not source images or cropped scans.
- **Tablet:** [Kanji alive](https://github.com/kanjialive/kanji-data-media), CC BY 4.0, source commit `e1e24d39fc43e839948a8c7e99743b0994dedad5`. 36 handwritten kanji from the final image frames of native Japanese writers' Wacom Cintiq stroke-order videos. Fixed hash selection of 12 each from three stroke-count strata (1–4, 5–8, 9+). The frame is an actual recorded digital pen image, not a KanjiVG trajectory rendering. Label obtained from published CSV.
- Both sources: automatic foreground polarity, Otsu, ink bounds, longest-64px on 80px canvas; no label input for recognition. No source frame timing or force is used to fit the reconstruction.

| Test | N | Top 1 | Top 6 | Top 10 | correct label + dictionary stroke count |
|---|---:|---:|---:|---:|---:|
| Scanned hiragana | 100 | 35 | 64 | 68 | 27 |
| Native tablet kanji | 36 | 32 | 35 | 35 | 20 |

No exceptions in 136 crops. Correct dictionary count does **not** verify pen order or actual writer count for scans. A test row assembled from six real scanned crops (not a genuine continuous handwritten sentence) produced 7 auto-segmented boxes instead of 6; い was split. With supplied boxes, number correct but only 3/6 recognized. Main next task is kana recognition, handling confusable small kana and multi-component glyph segmentation. Do not narrow a general Japanese recognizer to a known test label set or use the held-out labels to select candidates.

To reproduce, download the original data from the two source commits. The benchmark verifies checksums:
```sh
python scripts/benchmark_images.py --paper /path/to/hiragana_images.zip --kanji /path/to/animations-mp4.zip --mapping /path/to/ka_data.csv
```
Requires FFmpeg installed for actual video frame extraction. Detailed numerical results: [real_image_evaluation.json](../reports/real_image_evaluation.json). No raw unlicensed paper scan images in Git.

## Character segmentation, separate from recognition and stroke reconstruction

A separate dynamic programming pass evaluates candidate groups with the exact
existing vector recognition score. It does not use stroke order or the test
labels. The six-crop development row now yields the correct six boundaries,
while the incorrect character labels remain visible. Six additional rows from
previously untested individual paper scans (indices 1, 14, 2, 15, 3, 16) total
30 characters; three have normal 96 px tile pitch and three have fixed close
12/18/25 px ink gaps. These are composites of real scans, not original
multi-character handwriting. Exact boxes increased from 22/30 to 27/30;
split references fell from 8 to 2; false merged predictions increased from 0
to 1; completely correct row boundaries increased from 0/6 to 4/6.
No new scan labels were used to change the coefficient after the fresh test.
Recognition, including normal/small kana confusion, remains a separate problem.
The output retains the projection baseline and two scored alternatives.
A user can select the legacy projection or provide explicit boxes.

Reproduce from the same checksum-pinned paper ZIP and KanjiVG:
```sh
python scripts/benchmark_segmentation.py --paper /path/to/hiragana_images.zip --archive kanjivg.zip --work /tmp/handstroke-segmentation --output reports/segmentation_evaluation.json
```
No raw scan or mask is committed. Report contains numerical boundaries and
labels only, not private user data or actual writer timing/pressure.
