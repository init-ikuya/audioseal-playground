"""透かし入り音声にかける加工（攻撃）の定義.

各関数は 16kHz モノラル float32 の配列を受け取り、同じ形式の配列を返す。
"""

import subprocess
import tempfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

from wmlab.audio import SR, decode_with_ffmpeg, resample, save

Attack = Callable[[np.ndarray], np.ndarray]


def identity(x: np.ndarray) -> np.ndarray:
    return x


def ffmpeg_roundtrip(ext: str, *encode_args: str) -> Attack:
    """ffmpeg でエンコードしてからデコードし直す."""

    def attack(x: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.wav"
            dst = Path(tmp) / f"out.{ext}"
            save(src, x)
            subprocess.run(["ffmpeg", "-v", "warning", "-y", "-i", str(src), *encode_args, str(dst)], check=True)
            y = decode_with_ffmpeg(dst)
        return fit_length(y, len(x))

    return attack


def ffmpeg_filter(af: str) -> Attack:
    """長さが変わる加工（速度・ピッチ変更）用。長さは揃えない."""

    def attack(x: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.wav"
            dst = Path(tmp) / "out.wav"
            save(src, x)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, str(dst)], check=True)
            return decode_with_ffmpeg(dst)

    return attack


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    """コーデックの遅延・パディングで変わった長さを元に戻す."""
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def gain(db: float) -> Attack:
    return lambda x: np.clip(x * 10 ** (db / 20), -1.0, 1.0)


def white_noise(snr_db: float, seed: int = 0) -> Attack:
    def attack(x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(len(x)).astype(np.float32)
        scale = np.sqrt(np.mean(x**2) / (np.mean(noise**2) * 10 ** (snr_db / 10)))
        return x + scale * noise

    return attack


def butter_filter(kind: str, cutoff_hz: float, order: int = 8, zero_phase: bool = True) -> Attack:
    """バターワースフィルタ.

    zero_phase=True では往復でかけて位相をずらさず、帯域だけを削る。
    False では通常の IIR フィルタとしてかけるので、カットオフ付近の位相（時間方向の位置）もずれる。
    """
    sos = butter(order, cutoff_hz, btype=kind, fs=SR, output="sos")
    apply = sosfiltfilt if zero_phase else sosfilt
    return lambda x: apply(sos, x).astype(np.float32)


def pad_front(samples: int) -> Attack:
    return lambda x: np.concatenate([np.zeros(samples, dtype=np.float32), x])


def crop_front(samples: int) -> Attack:
    return lambda x: x[samples:]


def resample_speed(rate: float) -> Attack:
    """リサンプリングによる再生速度の変更。テープの早回しと同じで音程も変わる."""
    frac = Fraction(str(rate)).limit_denominator(100000)
    return lambda x: resample_poly(x, frac.denominator, frac.numerator).astype(np.float32)


def resample_roundtrip(mid_sr: int) -> Attack:
    return lambda x: fit_length(resample(resample(x, SR, mid_sr), mid_sr, SR), len(x))


def tempo(rate: float) -> Attack:
    # 音程を保ったまま再生速度だけ変える（タイムストレッチ）
    return ffmpeg_filter(f"atempo={rate}")


def trim_edges(attack: Attack, seconds: float = 0.5) -> Attack:
    """加工したあとに先頭と末尾を切り落とす.

    atempo は先頭と末尾の短い区間を元の波形のまま出力する。
    その区間だけで検出できてしまうので、中央部分だけの結果も測る。
    """
    n = int(SR * seconds)
    return lambda x: attack(x)[n:-n]


def pitch(semitones: float) -> Attack:
    # サンプルレートを書き換えて音程を変え、atempo で長さを元に戻す
    ratio = 2 ** (semitones / 12)
    return ffmpeg_filter(f"asetrate={SR * ratio:.0f},aresample={SR},atempo={1 / ratio:.6f}")


ATTACKS: dict[str, tuple[str, Attack]] = {
    "none": ("なし", identity),
    # 圧縮
    "mp3_128k": ("圧縮", ffmpeg_roundtrip("mp3", "-c:a", "libmp3lame", "-b:a", "128k")),
    "mp3_64k": ("圧縮", ffmpeg_roundtrip("mp3", "-c:a", "libmp3lame", "-b:a", "64k")),
    "mp3_32k": ("圧縮", ffmpeg_roundtrip("mp3", "-c:a", "libmp3lame", "-b:a", "32k")),
    "aac_128k": ("圧縮", ffmpeg_roundtrip("m4a", "-c:a", "aac", "-b:a", "128k")),
    "aac_32k": ("圧縮", ffmpeg_roundtrip("m4a", "-c:a", "aac", "-b:a", "32k")),
    "opus_32k": ("圧縮", ffmpeg_roundtrip("opus", "-c:a", "libopus", "-b:a", "32k")),
    "opus_12k": ("圧縮", ffmpeg_roundtrip("opus", "-c:a", "libopus", "-b:a", "12k")),
    # 信号処理
    "resample_8k": ("信号処理", resample_roundtrip(8000)),
    "gain_-10db": ("信号処理", gain(-10)),
    "gain_+6db": ("信号処理", gain(6)),
    "noise_snr30": ("信号処理", white_noise(30)),
    "noise_snr20": ("信号処理", white_noise(20)),
    "noise_snr10": ("信号処理", white_noise(10)),
    # フィルタ（位相をずらさず帯域だけ削る）
    "lowpass_4k": ("フィルタ", butter_filter("lowpass", 4000)),
    "lowpass_2k": ("フィルタ", butter_filter("lowpass", 2000)),
    "lowpass_1k": ("フィルタ", butter_filter("lowpass", 1000)),
    "highpass_300": ("フィルタ", butter_filter("highpass", 300)),
    "highpass_1k": ("フィルタ", butter_filter("highpass", 1000)),
    "highpass_1.5k": ("フィルタ", butter_filter("highpass", 1500)),
    # フィルタ（通常の IIR。位相もずれる）
    "lowpass_4k_iir": ("フィルタ（位相ずれあり）", butter_filter("lowpass", 4000, zero_phase=False)),
    "highpass_1k_iir": ("フィルタ（位相ずれあり）", butter_filter("highpass", 1000, zero_phase=False)),
    # 時間方向のずれ（中身は変えず、位置だけずらす）
    # 検出器は 320 サンプル（20ms）ごとに 1 フレームを処理するので、320 の倍数とそれ以外を比べる
    "pad_1": ("時間ずれ", pad_front(1)),
    "pad_8": ("時間ずれ", pad_front(8)),
    "pad_80": ("時間ずれ", pad_front(80)),
    "pad_160": ("時間ずれ", pad_front(160)),
    "pad_240": ("時間ずれ", pad_front(240)),
    "pad_319": ("時間ずれ", pad_front(319)),
    "pad_320": ("時間ずれ", pad_front(320)),
    "pad_8000": ("時間ずれ", pad_front(8000)),
    "crop_8": ("時間ずれ", crop_front(8)),
    "crop_240": ("時間ずれ", crop_front(240)),
    "crop_8000": ("時間ずれ", crop_front(8000)),
    # 速度・音程の変更
    "tempo_0.9": ("速度・音程", tempo(0.9)),
    "tempo_1.1": ("速度・音程", tempo(1.1)),
    "tempo_1.25": ("速度・音程", tempo(1.25)),
    "trim_only": ("速度・音程", trim_edges(identity)),
    "tempo_0.9_trim": ("速度・音程", trim_edges(tempo(0.9))),
    "tempo_1.1_trim": ("速度・音程", trim_edges(tempo(1.1))),
    "tempo_1.25_trim": ("速度・音程", trim_edges(tempo(1.25))),
    "speed_0.8": ("速度・音程", resample_speed(0.8)),
    "speed_0.99": ("速度・音程", resample_speed(0.99)),
    "speed_1.01": ("速度・音程", resample_speed(1.01)),
    "speed_1.05": ("速度・音程", resample_speed(1.05)),
    "speed_1.1": ("速度・音程", resample_speed(1.1)),
    "speed_1.25": ("速度・音程", resample_speed(1.25)),
    "pitch_-2st": ("速度・音程", pitch(-2)),
    "pitch_+2st": ("速度・音程", pitch(2)),
}
