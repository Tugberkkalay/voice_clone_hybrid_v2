from __future__ import annotations

from pathlib import Path
from typing import Tuple, List

import numpy as np
import soundfile as sf
import librosa


def load_audio(path: Path | str, target_sr: int | None = None) -> Tuple[np.ndarray, int]:
    """
    Ses dosyasını yükler, mono'ya çevirir, gerekirse yeniden örnekler.
    Dönen: (waveform, sample_rate)
    """
    path = Path(path)
    # Librosa, ffmpeg destekli birçok formatı okuyabiliyor
    y, sr = librosa.load(path.as_posix(), sr=None, mono=False)

    # Stereo ise mono'ya indir
    if y.ndim > 1:
        y = np.mean(y, axis=0)

    if target_sr is not None and sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return y.astype(np.float32), sr


def normalize_peak(y: np.ndarray, peak_level: float = 0.98) -> np.ndarray:
    """
    Basit peak normalizasyonu: en büyük genliği peak_level'e getirir.
    """
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * peak_level
    return y.astype(np.float32)


def trim_silence(y: np.ndarray, top_db: int = 30) -> np.ndarray:
    """
    Baş ve sondaki sessiz kısımları kırpar.
    """
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt.astype(np.float32)


def split_into_segments(
    y: np.ndarray,
    sr: int,
    segment_duration: float = 5.0,
    min_segment_duration: float | None = None,
) -> List[np.ndarray]:
    """
    Tek bir uzun waveform'u sabit uzunlukta segmentlere böler.
    Örn: 5 sn'lik parçalara.
    Çok kısa kuyruk parçayı (min_segment_duration altında ise) atlar.
    """
    if min_segment_duration is None:
        min_segment_duration = segment_duration / 2.0

    seg_len = int(segment_duration * sr)
    min_len = int(min_segment_duration * sr)

    segments: List[np.ndarray] = []
    total_samples = len(y)

    for start in range(0, total_samples, seg_len):
        end = min(start + seg_len, total_samples)
        chunk = y[start:end]
        if len(chunk) < min_len:
            # çok kısa kuyruk parçayı atla
            continue
        segments.append(chunk.astype(np.float32))

    return segments


def save_wav(path: Path | str, y: np.ndarray, sr: int) -> None:
    """
    Waveform'u 16-bit PCM WAV olarak kaydeder.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path.as_posix(), y, sr, subtype="PCM_16")
