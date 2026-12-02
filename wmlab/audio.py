"""音声の読み書きと AudioSeal モデルまわりの共通処理."""

import subprocess
from functools import cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audioseal import AudioSeal
from scipy.signal import resample_poly

# AudioSeal の公開モデルは 16kHz で学習されており、sample_rate 引数は無視される。
# そのため埋め込み・検出はすべて 16kHz モノラルで行う。
SR = 16000
NBITS = 16


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    g = gcd(sr_from, sr_to)
    return resample_poly(x, sr_to // g, sr_from // g).astype(np.float32)


def load(path: Path) -> np.ndarray:
    """任意の音声・動画ファイルを 16kHz モノラル float32 で読み込む.

    wav 以外（mp3 / m4a / mp4 など）は ffmpeg でデコードする。
    """
    if path.suffix.lower() == ".wav":
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return resample(x.mean(axis=1), sr, SR)
    return decode_with_ffmpeg(path)


def decode_with_ffmpeg(path: Path) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def save(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, sr, subtype="PCM_16")


@cache
def generator():
    model = AudioSeal.load_generator("audioseal_wm_16bits")
    model.eval()
    return model


@cache
def detector():
    model = AudioSeal.load_detector("audioseal_detector_16bits")
    model.eval()
    return model


def make_message(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (1, NBITS), generator=g)


@torch.no_grad()
def embed(x: np.ndarray, message: torch.Tensor) -> np.ndarray:
    wav = torch.from_numpy(x).float()[None, None, :]
    wm = generator().get_watermark(wav, message=message)
    return (wav + wm).squeeze().numpy()


@torch.no_grad()
def frame_probs(x: np.ndarray) -> np.ndarray:
    """サンプルごとの「透かしあり」確率を返す（局所検出用）."""
    return _forward(x)[0]


@torch.no_grad()
def detect(x: np.ndarray) -> tuple[float, torch.Tensor]:
    """(検出スコア, 復号した 16bit メッセージ) を返す.

    検出スコアはサンプルごとの「透かしあり」確率をクリップ全体で平均した値。
    AudioSeal の論文がクリップ単位の判定に使っているのと同じ量。
    """
    probs, message = _forward(x)
    return float(probs.mean()), message


def _forward(x: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    wav = torch.from_numpy(np.ascontiguousarray(x)).float()[None, None, :]
    result, message = detector()(wav)
    return result[0, 1, :].numpy(), (message > 0.5).int()


def bit_accuracy(decoded: torch.Tensor, message: torch.Tensor) -> float:
    return float((decoded == message).float().mean())
