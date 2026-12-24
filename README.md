# Hand Stroke / JPStroke

日本語手書き画像から文字候補、線中心・連続ストローク候補、辞書に沿った筆順、相対筆圧・推定速度のJSONを出力するオフラインPython実装です。

## 実行

```sh
python -m pip install -e .
python scripts/fetch_data.py
python -m unittest discover -s tests -v
python -m handstroke input.png --output stroke_result.json
# 縦書き
python -m handstroke input.png --orientation vertical
# 従来の投影分割を使いたい場合（比較・曖昧境界の確認）
python -m handstroke input.png --segmentation projection
# 検証画像の文字位置が既知の場合（通常は自動分割）
python -m handstroke input.png --boxes boxes.json --output stroke_result.json
# 独立データでの比較検証
python scripts/benchmark_independent.py
```

初回は6,623文字の辞書インデックスを構築します。キャッシュは再生成可能でGit管理対象外です。KanjiVGとTomoeをSHAで固定し、配布許諾に従って取得します。[出典とライセンス](docs/THIRD_PARTY.md)

## 処理
1. 二値化し、複数文字の境界候補を投影で抽出。文字認識のベクトル距離で分割・結合を動的計画法で比較し、元の投影分割と上位2候補も残す。各文字の細線化、交差・枝・端点から骨格グラフを作る。
2. 60度以上の屈曲でベクトルに分割し、左上基準に表現。接続・分割候補、枝の往復・ループ候補を保つ。
3. ベクトル集合の高速検索と距離・方向・位置・グループの比較で文字候補を検索。別のラスター形状検索も比較可能。
4. 認識した文字を固定し、KanjiVGの画番号・向き・順序に沿って元画像骨格を独立に探索する。検索用のベクトル分割・本数・接続候補は復元の制約にしない。
5. 元の線上で得られた画の経路と欠損・曖昧さを明示。線幅から相対筆圧、開始・終点の低速化・折返し減速から推定時刻を付ける。

静止画像だけでは、実際に書いた筆順・時刻・力・重ね書きを一意に復元できません。出力は仮説であり、測定値ではありません。文字順位と経路の順位は分離しています。実筆跡の時刻・圧力センサー等を使う場合のみ測定値と比較できます。

## 検証
Tomoeの独立した順序付き座標データを80字ラスタ化し、32字の開発セットと48字の未調整評価セットに分離。KanjiVG由来の合成データでない一方、実際の写真や時間付きタブレットログではありません。詳細は [検証結果](reports/independent_evaluation.json) を参照。

Gitには展開したソースと検証結果を保存し、圧縮ファイルや名称の日付・リビジョンは使用しません。履歴はGitコミットで管理します。

## ディレクトリ構成

- `src/handstroke/` 実装パッケージ（文字認識・候補生成・運筆復元）
- `scripts/` 辞書取得・再現検証の入口
- `tests/` 自動テスト
- `reports/` 検証結果・条件
- `docs/` データ出典・ライセンス
- ルート：README、依存・パッケージ設定のみ。

## 実手書き画像で追加検証
紙の手書きスキャン100字で1位35・上位10位68、実ペンで書いた漢字動画の画像36字で1位32・上位10位35。文字と辞書画数の同時一致はそれぞれ27、20。従来の投影分割では実画像6字を7字に誤分割していました。新しいベクトル距離DPは同じ既報行を6字に戻しましたが、認識結果の誤りは残ります。[実画像評価](docs/REAL_IMAGE_TEST.md)

### Recognition and stroke reconstruction are separate

The retrieval stage creates search vectors (including alternative junction
walks) and chooses the recognized label. The reconstruction stage takes only
that frozen label and the original glyph mask. It reads the KanjiVG numeric
stroke IDs in order, fits their guides to the ink, and routes over adjacent
pixels of the original skeleton. Search path count/order are not constraints.
`best_ordered_trajectory.strokes` contains ordered stroke IDs and separate
`fragments`, not a line through missing ink. Inspect `status`, coverage,
unsupported guide fraction, reused-edge fraction, and gaps. Even a complete
dictionary stroke count is not proof of correct historical stroke order.
The reconstruction is provisional; no timing or force is measured.

Paired reconstruction report: `reports/reconstruction_evaluation.json`
(frozen recognition labels, independent Tomoe rasterized ordered reference
and existing real images). Run `scripts/benchmark_reconstruction.py` with
the same pinned inputs and normalized image directory. The former search
walk ranking is retained only for diagnostics.

When the first route contains exactly one substantive fragment and only isolated
anchor vertices on unrelated components, the reconstruction also tries the same
stroke on the substantive component alone. It accepts that alternative only
with bounded endpoint, bidirectional guide residual and path length. It never
joins two substantive fragments or draws across missing ink. The diagnostic
records the reassignment. In the frozen ordered benchmark the strict pass
count changed from 9 to 11 on development and 11 to 16 on the 48-character
holdout; recognition was unchanged. The latter is a paired evaluation of the
same previously reported holdout, not an independent new test set. Full,
gapped, missing, dictionary-count-variant and recognition failures are reported
separately; ordered and order-free shape scores are distinct.

### 文字境界と文字判定は別評価

投影区間の隣接結合候補を同じベクトル検索で採点し、区間数で正規化した比較と小さい境界事前項でDPを解く。辞書の画順はここでは使用しない。
既報の6字行（開発）では5/6→6/6境界一致。未使用の紙スキャン30字を6行に配置した別評価では、完全一致ボックス22→27、過分割8→2、誤結合0→1、全境界一致0→4行。文字判定とは別であり、重なりのない独立スキャンを並べた行であって自然な連続筆記ではない。狭い実字間では誤結合が残る。JSONに投影結果、候補ラベル、採点と上位2分割を出す。必要なら `--segmentation projection` または明示ボックスで選択できる。
[再現スクリプト](scripts/benchmark_segmentation.py) ・ [固定評価](reports/segmentation_evaluation.json)。

### Optional brush-page cleanup (comparison feature)

For scanned brush-kaisho teaching pages with a closed printed frame, use
`--preprocess frame` or `--preprocess frame_deskew`. Default `none` retains the
old behavior. The option is incompatible with explicit source-image boxes.
Only large enclosed background cavities, robust geometric edge fits, and
multiline ink evidence permit cleanup; unframed or uncertain pages are left
unchanged. Frame-connected ink is preserved on the interior side, but actual
overlap at the frame contact is inherently ambiguous and flagged. Compact
ancillary ink outside the frame is retained, not silently discarded.
Low-ink projection valleys can propose separate text lines after accepted
cleanup; original no-cut alternatives and observed crossing evidence are
reported in `preprocessing.line_partition`. No observed ink is discarded by
the line bounds, and no recognition candidate or dictionary order is used to
select a line cut.

With `frame_deskew`, all output boxes, paths and offsets are in working-image
coordinates; map `[x,y,1]` back to original image coordinates using
`preprocessing.working_to_source` (2×3 matrix). Nearest-neighbor rasterization
is used only on eligible, near-uniformly tilted detected frames; exact
original raster continuity at a frame contact is not guaranteed. See
`docs/page_preprocessing.md` for limitations and independent test results.

### Bounded review for unresolved page/character candidates

All three production CLI segmentation modes (vector_dp, projection,
explicit --boxes) now share a per-ROI computational guard. Oversized or
over-complex candidate regions produce status: review_budget, an empty
candidate list, the stage and limit that was exceeded, and the observed
packed mask with a shape-bound digest. No invented character is substituted.
The review box remains in the output and is excluded from "query completed"
ink coverage. Source-space bounding coordinates and review-mask evidence
are also supplied; deskewed source and working masks are distinguished.

For a gray/dark historical paper scanned with still darker brush ink, the
automatic polarity inference may refuse the input. Explicit
--polarity dark-ink or --polarity light-ink selects the sign without
using recognition labels. The default auto is unchanged.

See docs/glyph_review_budget.md for computational limits/metadata and
reports/glyph_review_benchmark.md for real brush and regression evidence.

### Experimental vector geometry scoring

`handstroke image.png --scoring geometry_coalesced` compares long-axis
angle, absolute and relative position, lengths, and crossing/contact of
virtual collinear supports. `geometry_isolated` additionally weighs the
position of detached short marks. The default remains `legacy`.
See [the scoring design](docs/spatial_scoring.md) and
[benchmark](reports/spatial_scoring_benchmark.md). Stroke-order and
pressure/speed inference remain separate.

Experimental coarse retrieval modes:
`--retrieval expanded|relational|diverse` and optional multiline
`--preprocess column_border`. See [design](docs/coarse_retrieval.md)
and [reconstructed benchmark](reports/coarse_retrieval_benchmark.md).
Production defaults are unchanged.
