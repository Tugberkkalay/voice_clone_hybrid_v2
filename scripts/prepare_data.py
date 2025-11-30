from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from engines.common.audio_utils import (
    load_audio,
    normalize_peak,
    trim_silence,
    split_into_segments,
    save_wav,
)


def process_user_recordings(
    user_id: str,
    input_dir: Path,
    data_root: Path = Path("data"),
    target_sr_48k: int = 48000,
    tts_sr_24k: int = 24000,
    segment_duration: float = 5.0,
) -> None:
    """
    Belirli bir kullanıcının ham kayıtlarını işler:
      - 48k mono'ya çevir, normalize et, sessizliği kırp
      - 5 sn'lik parçalara böl (RVC için 48k)
      - Aynı parçaları 24k'ye downsample edip XTTS için kaydet
      - Basit bir metadata.json üretir
    """

    input_dir = input_dir.expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"Girdi klasörü bulunamadı: {input_dir}")

    user_base = data_root / "processed" / f"user_{user_id}"
    full_48k_dir = user_base / "full_48k"
    clips_48k_dir = user_base / "clips_48k"
    clips_24k_dir = user_base / "clips_24k"

    full_48k_dir.mkdir(parents=True, exist_ok=True)
    clips_48k_dir.mkdir(parents=True, exist_ok=True)
    clips_24k_dir.mkdir(parents=True, exist_ok=True)

    audio_exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
    files = sorted(
        [p for p in input_dir.rglob("*") if p.suffix.lower() in audio_exts]
    )

    if not files:
        print(f"[WARN] {input_dir} altında ses dosyası bulunamadı.")
        return

    print(f"[INFO] Kullanıcı: {user_id}")
    print(f"[INFO] Bulunan dosya sayısı: {len(files)}")

    segments_meta: List[Dict] = []
    seg_index = 0

    for f in files:
        print(f"[INFO] İşleniyor: {f.name}")
        y, sr = load_audio(f, target_sr=target_sr_48k)
        y = trim_silence(y, top_db=30)
        y = normalize_peak(y, peak_level=0.98)

        if len(y) < int(1.0 * sr):
            print(f"[WARN] {f.name} çok kısa, atlanıyor.")
            continue

        # Tam halini 48k olarak kaydet (isteğe bağlı ama debug için iyi)
        clean_path = full_48k_dir / f"{f.stem}_clean_48k.wav"
        save_wav(clean_path, y, sr)

        # Segmentlere böl
        segments = split_into_segments(
            y,
            sr,
            segment_duration=segment_duration,
            min_segment_duration=segment_duration / 2.0,
        )

        for seg in segments:
            seg_len_s = len(seg) / sr

            # 48k segment kaydı (RVC)
            seg_48k_path = clips_48k_dir / f"seg_{seg_index:04d}_48k.wav"
            save_wav(seg_48k_path, seg, sr)

            # 24k segment (XTTS)
            seg_24k = librosa.resample(seg, orig_sr=sr, target_sr=tts_sr_24k)
            seg_24k_path = clips_24k_dir / f"seg_{seg_index:04d}_24k.wav"
            save_wav(seg_24k_path, seg_24k, tts_sr_24k)

            segments_meta.append(
                {
                    "index": seg_index,
                    "src_file": f.name,
                    "path_48k": seg_48k_path.as_posix(),
                    "path_24k": seg_24k_path.as_posix(),
                    "duration_sec": round(float(seg_len_s), 3),
                }
            )
            seg_index += 1

    # Metadata kaydı
    meta_path = user_base / "metadata_segments.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "user_id": user_id,
                "num_segments": len(segments_meta),
                "segments": segments_meta,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[INFO] Toplam segment sayısı: {len(segments_meta)}")
    print(f"[INFO] Metadata: {meta_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kullanıcı ses kayıtlarını RVC & XTTS için hazırlar."
    )
    parser.add_argument("--user-id", required=True, help="Kullanıcı ID (örn: u001)")
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Ham kayıtların bulunduğu klasör (data/raw_recordings/... )",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=5.0,
        help="Segment süresi (saniye). Varsayılan: 5.0",
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Data kök klasörü. Varsayılan: 'data'",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_user_recordings(
        user_id=args.user_id,
        input_dir=Path(args.input_dir),
        data_root=Path(args.data_root),
        segment_duration=args.segment_duration,
    )
