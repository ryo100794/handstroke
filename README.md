# Hand Stroke / JPStroke

日本語手書き画像から文字候補、線中心・連続ストローク候補、辞書に沿った筆順、相対筆圧・推定速度のJSONを出力するオフラインPython実装です。

## 実行

```sh
python -m pip install -r requirements.txt
python fetch_data.py
python -m unittest -v test_junction test_retrace test_independent
python stroke.py input.png --output stroke_result.json
# 縦書き
python stroke.py input.png --orientation vertical
# 検証画像の文字位置が既知の場合（通常は自動分割）
python stroke.py input.png --boxes boxes.json --output stroke_result.json
# 独立データでの比較検証
python benchmark_independent.py
```

初回は6,623文字の辞書インデックスを構築します。キャッシュは再生成可能でGit管理対象外です。KanjiVGとTomoeをSHAで固定し、配布許諾に従って取得します。[出典とライセンス](THIRD_PARTY.md)

## 処理
1. 二値化、細線化、交差・枝・端点から骨格グラフを作る。
2. 60度以上の屈曲でベクトルに分割し、左上基準に表現。接続・分割候補、枝の往復・ループ候補を保つ。
3. ベクトル集合の高速検索と距離・方向・位置・グループの比較で文字候補を検索。別のラスター形状検索も比較可能。
4. 同じ候補文字の辞書の各画と、実際の連続候補経路の位置・形状・方向を比較。割当最適化と不足画ペナルティで経路候補を順位付けする。
5. 画数一致時は辞書の書き順／向きに整列。違う場合は曖昧さを明示する。線幅から相対筆圧、開始・終点の低速化・折返し減速から推定時刻を付ける。

静止画像だけでは、実際に書いた筆順・時刻・力・重ね書きを一意に復元できません。出力は仮説であり、測定値ではありません。文字順位と経路の順位は分離しています。実筆跡の時刻・圧力センサー等を使う場合のみ測定値と比較できます。

## 検証
Tomoeの独立した順序付き座標データを80字ラスタ化し、32字の開発セットと48字の未調整評価セットに分離。KanjiVG由来の合成データでない一方、実際の写真や時間付きタブレットログではありません。詳細は [検証結果](reports/independent_evaluation.json) を参照。

Gitには展開したソースと検証結果を保存し、圧縮ファイルや名称の日付・リビジョンは使用しません。履歴はGitコミットで管理します。
