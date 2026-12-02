"""data/raw/ の各音声に透かしを入れ、加工ごとの検出結果を results/attacks.csv に書き出す.

透かしなしの元音声にも同じ加工をかけて検出し、透かし入りと区別できるかを調べる。
メッセージの復号精度は、偶然の一致に左右されないよう、音声ごとに複数のメッセージで測る。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wmlab.attacks import ATTACKS
from wmlab.audio import bit_accuracy, detect, embed, load, make_message

# 論文がクリップ単位の判定に使っている既定のしきい値
THRESHOLD = 0.5


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """透かし入りのスコアが透かしなしのスコアを上回る確率（ROC AUC）."""
    greater = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(greater + ties / 2)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (category, attack), g in df.groupby(["category", "attack"], sort=False):
        wm = g[g.audio == "watermarked"]
        orig = g[g.audio == "original"]
        rows.append(
            {
                "category": category,
                "attack": attack,
                "score_wm": wm.score.mean(),
                "score_orig": orig.score.mean(),
                "auc": auc(wm.score.to_numpy(), orig.score.to_numpy()),
                "tpr@0.5": (wm.score > THRESHOLD).mean(),
                "fpr@0.5": (orig.score > THRESHOLD).mean(),
                "bit_acc_wm": wm.bit_acc.mean(),
                # 透かしなしの音声から復号したビット列との一致率。0.5 前後になるはずの基準値
                "bit_acc_chance": orig.bit_acc.mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--messages", type=int, default=4, help="音声 1 本あたりに試すメッセージの数")
    args = parser.parse_args()

    rows = []
    for i, path in enumerate(sorted(args.raw.glob("*.wav"))):
        original = load(path)
        messages = [make_message(i * 1000 + m) for m in range(args.messages)]
        watermarked = [embed(original, message) for message in messages]
        for name, (category, attack) in ATTACKS.items():
            base = {"file": path.name, "category": category, "attack": name}
            score, decoded = detect(attack(original))
            for m, message in enumerate(messages):
                rows.append({**base, "audio": "original", "message": m, "score": score, "bit_acc": bit_accuracy(decoded, message)})
            for m, (message, x) in enumerate(zip(messages, watermarked)):
                score_wm, decoded_wm = detect(attack(x))
                rows.append({**base, "audio": "watermarked", "message": m, "score": score_wm, "bit_acc": bit_accuracy(decoded_wm, message)})
        print(f"done: {path.name}")

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "attacks.csv", index=False)

    summary = summarize(df)
    summary.to_csv(args.out / "attacks_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
