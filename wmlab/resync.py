"""検出する側で開始位置をずらして試すと、位置ずれの影響を取り除けるかを調べる.

検出器は 320 サンプルごとに 1 フレームを処理するので、先頭を 0〜319 サンプル切り落とした
音声をそれぞれ検出し、検出スコアが最も高い位置を採用する。
結果は results/resync.csv に書き出す。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wmlab.attacks import ATTACKS
from wmlab.audio import bit_accuracy, detect, embed, load, make_message
from wmlab.evaluate import auc

FRAME = 320
TARGETS = ["none", "pad_8", "pad_240", "crop_8", "crop_240", "lowpass_4k_iir", "highpass_1k_iir", "tempo_1.1", "speed_1.01", "speed_1.25"]


def best_offset(x: np.ndarray, step: int) -> np.ndarray:
    offset = max(range(0, FRAME, step), key=lambda o: detect(x[o:])[0])
    return x[offset:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--step", type=int, default=4, help="試す開始位置の間隔（サンプル）")
    args = parser.parse_args()

    rows = []
    for i, path in enumerate(sorted(args.raw.glob("*.wav"))):
        original = load(path)
        message = make_message(i * 1000)
        watermarked = embed(original, message)
        for name in TARGETS:
            attack = ATTACKS[name][1]
            for audio, x in (("watermarked", watermarked), ("original", original)):
                y = attack(x)
                for method, z in (("plain", y), ("resync", best_offset(y, args.step))):
                    score, decoded = detect(z)
                    rows.append({"file": path.name, "attack": name, "audio": audio, "method": method, "score": score, "bit_acc": bit_accuracy(decoded, message)})
        print(f"done: {path.name}")

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "resync.csv", index=False)

    summary = []
    for (attack, method), g in df.groupby(["attack", "method"], sort=False):
        wm, orig = g[g.audio == "watermarked"], g[g.audio == "original"]
        summary.append(
            {
                "attack": attack,
                "method": method,
                "score_wm": wm.score.mean(),
                "score_orig": orig.score.mean(),
                "score_orig_max": orig.score.max(),
                "auc": auc(wm.score.to_numpy(), orig.score.to_numpy()),
                "bit_acc_wm": wm.bit_acc.mean(),
            }
        )
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / "resync_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
