# audioseal-playground

Meta の音声電子透かし [AudioSeal](https://github.com/facebookresearch/audioseal) が、日本語の音声に対してどんな加工に耐え、どんな加工で消えるのかを検証するためのコードです。

## セットアップ

```sh
uv sync
```

音声の合成には [VOICEVOX](https://voicevox.hiroshiba.jp/) を使います。事前に VOICEVOX（または VOICEVOX ENGINE）を起動しておいてください。加工には ffmpeg（libmp3lame / libopus 付き）を使います。

## 使い方

```sh
# 1. texts.txt の各行を春日部つむぎの声で合成して data/raw/ に保存
uv run python -m wmlab.synth

# 2. 透かしを入れて各種の加工をかけ、検出確率とビット正解率を results/attacks.csv に出力
uv run python -m wmlab.evaluate

# 3. 音声の一部だけを透かし入りに差し替え、区間を特定できるかを調べる
uv run python -m wmlab.splice

# 4. 検出する側で開始位置をずらして試すと、位置ずれの影響を取り除けるかを調べる
uv run python -m wmlab.resync

```

## 実験結果

記事で扱った全加工条件の集計は [results/attacks_summary.csv](results/attacks_summary.csv)、開始位置を探す実験の集計は [results/resync_summary.csv](results/resync_summary.csv) にあります。素材は春日部つむぎの合成音声20文、基本の評価は1文につき4種類の16bitメッセージを使用しています。

## 指標

`wmlab.evaluate` は、加工ごとの集計を `results/attacks_summary.csv` に出力します。

- `score_wm` / `score_orig`: 検出スコアの平均（透かし入り / 透かしなし）。検出スコアは、サンプルごとの「透かしあり」確率をクリップ全体で平均した値で、AudioSeal の論文がクリップ単位の判定に使っているものと同じです
- `auc`: 検出スコアで透かし入りと透かしなしをどれだけ分けられるか（ROC AUC）。1.0 なら完全に分けられ、0.5 なら区別できません
- `tpr@0.5` / `fpr@0.5`: 論文の既定のしきい値 0.5 で判定したときの検出率と誤検出率
- `bit_acc_wm`: 埋め込んだ 16bit メッセージのうち、正しく復号できたビットの割合
- `bit_acc_chance`: 透かしなしの音声から復号したビット列との一致率。偶然の一致の基準値で、0.5 前後になります

特定のメッセージに結果が左右されないよう、音声 1 本につき複数のメッセージ（既定で 4 個）を埋め込んで測っています。

## 注意

- AudioSeal の公開モデルは 16kHz で動作するため、すべての音声を 16kHz モノラルに変換してから埋め込み・検出しています
- 検出器は 320 サンプル（20ms）ごとに 1 フレームを処理します。加工で音声の位置がずれると結果が大きく変わるため、フィルタは位相をずらさない版（既定）と位相がずれる版（`*_iir`）を分け、位置だけをずらす加工（`pad_*` / `crop_*`）も用意しています
- FFmpeg の `atempo`（タイムストレッチ）は、先頭と末尾の短い区間を元の波形のまま出力します。その区間だけで検出できてしまうので、加工後に先頭と末尾を 0.5 秒ずつ切り落とした版（`*_trim`）も測っています
- 合成した音声や加工後の音声はリポジトリに含めていません。各自で生成してください
