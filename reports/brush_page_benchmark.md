# Brush-page benchmark (comparison, no generalized accuracy claim)

Fixed recognizer: Git main 95ec264d26bda84af5482a8a3dd9c02dc2e0752c, KanjiVG
r20260714. Reference strings are used only after prediction for Levenshtein
CER and alignment exact matches. Main-body rectangles applied symmetrically
to both arms are not character boxes. No recognition label was supplied.

| Input / condition | Characters | Output | Exact | CER |
|---|---:|---:|---:|---:|
| Takahashi 1885 p11, prior six main-body characters, raw frame | 6 | 1 | 0 | 100% |
| Same body region, auto frame | 6 | 6 | 4 | 33.3% |
| Takahashi 1885 p12, new 12-char page, frame only | 12 | 6 | 3 | 75.0% |
| Same p12, frame + line valley (development after observed failure) | 12 | 11 | 5 | 58.3% |
| Uehara 1892 p6, previous 48-char page, whole body frame + valley | 48 | 39 | 9 | 81.25% |
| Konoe Iehisa, actual brush manuscript, seven main columns | 56 | 51 | 8 | 85.7% |

The earlier known-column Uehara test 36 outputs/10 exact/CER79.2% was a
different condition (manual column boundaries), not a before/after
comparison. The 1885 p12 raw projection count was 1; full-graph recognition
was terminated by the system during simultaneous tests, so no raw CER.
Fresh Takahashi p13 was frozen after the valley code had been determined:
800-pixel before/after masks were exactly identical with one projection
interval; frame-coverage refusal kept original ink intact. No accuracy
increase is asserted for this independent test. See private evidence for
any completed reruns. On unframed Konoe no cleanup was performed; its
trajectory results were 1 provisional, 50 review.

Sources: 高橋遂堂『楷書千字文』(1885), 国立国会図書館 DOI
https://doi.org/10.11501/853376 (public-domain scan);
上原椿邱『楷書千字文』(1892), https://doi.org/10.11501/853375
(public-domain scan); 近衛家煕筆『真草千字文』B-3285, 東京国立博物館所蔵,
文化遺産オンライン https://online.bunka.go.jp/db/heritages/detail/384067,
ColBase https://colbase.nich.go.jp/collection_items/tnm/B-3285,
credit CC BY https://jpsearch.go.jp/item/cobas-58025. Photographic input
cropped and analyzed; author/collection/rights retained in private report.
Raw images not committed to Git.

45 unit tests passed (baseline 39 + six new). Actual CLI with optional
cleanup on complete p11 returned exit 0, 11 predictions including the
separate ancillary and title regions. This is not main-body-only accuracy.
