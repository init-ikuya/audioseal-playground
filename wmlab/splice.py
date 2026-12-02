"""部分的な差し替えの検出（局所検出）を試す.

透かしなしの元音声のうち、中央の区間だけを透かし入り音声に差し替え、
サンプルごとの検出確率から差し替え区間を特定できるかを調べる。
10ms ごとに平均した確率を results/splice_<file>.csv に書き出す。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wmlab.audio import SR, embed, frame_probs, load, make_message

HOP = SR // 100  # 10ms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--start", type=float, default=1 / 3, help="差し替え開始位置（全体に対する割合）")
    parser.add_argument("--end", type=float, default=2 / 3, help="差し替え終了位置（全体に対する割合）")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    message = make_message()
    rows = []
    for path in sorted(args.raw.glob("*.wav")):
        original = load(path)
        watermarked = embed(original, message)
        a, b = int(len(original) * args.start), int(len(original) * args.end)
        spliced = original.copy()
        spliced[a:b] = watermarked[a:b]

        truth = np.zeros(len(original), dtype=bool)
        truth[a:b] = True
        sample_probs = frame_probs(spliced)
        pred = sample_probs > args.threshold

        tp = np.sum(pred & truth)
        rows.append(
            {
                "file": path.name,
                "truth_sec": f"{a / SR:.2f}-{b / SR:.2f}",
                "precision": tp / max(pred.sum(), 1),
                "recall": tp / truth.sum(),
                "iou": tp / np.sum(pred | truth),
            }
        )

        n = len(original) // HOP * HOP
        probs = sample_probs[:n].reshape(-1, HOP).mean(axis=1)
        pd.DataFrame(
            {"time_sec": np.arange(len(probs)) * HOP / SR, "prob": probs, "truth": truth[:n].reshape(-1, HOP).any(axis=1)}
        ).to_csv(args.out / f"splice_{path.stem}.csv", index=False)

    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
