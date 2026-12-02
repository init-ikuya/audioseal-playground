"""VOICEVOX ENGINE で texts.txt の各行を音声合成し data/raw/ に保存する.

事前に VOICEVOX（または VOICEVOX ENGINE）を起動しておくこと。
クレジット: VOICEVOX:春日部つむぎ
"""

import argparse
from pathlib import Path

import requests

KASUKABE_TSUMUGI_NORMAL = 8


def synthesize(text: str, speaker: int, host: str) -> bytes:
    query = requests.post(f"{host}/audio_query", params={"text": text, "speaker": speaker}, timeout=30)
    query.raise_for_status()
    wav = requests.post(f"{host}/synthesis", params={"speaker": speaker}, json=query.json(), timeout=60)
    wav.raise_for_status()
    return wav.content


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts", type=Path, default=Path("texts.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--speaker", type=int, default=KASUKABE_TSUMUGI_NORMAL)
    parser.add_argument("--host", default="http://127.0.0.1:50021")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    lines = [line.strip() for line in args.texts.read_text().splitlines() if line.strip()]
    for i, text in enumerate(lines):
        path = args.out / f"{i:02d}.wav"
        path.write_bytes(synthesize(text, args.speaker, args.host))
        print(f"{path}: {text}")


if __name__ == "__main__":
    main()
