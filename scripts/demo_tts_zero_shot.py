from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Proje kökünü sys.path'e ekle (scripts altından çalıştırırken lazım)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from engines.tts_engine.tts_engine import XttsEngine  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="XTTS v2 zero-shot voice cloning demo script."
    )
    parser.add_argument(
        "--user-id",
        required=True,
        help="Kullanıcı ID (örn: u001)",
    )
    parser.add_argument(
        "--ref-wav",
        required=True,
        help="Referans ses dosyası (örn: data/processed/user_u001/clips_24k/seg_0000_24k.wav)",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Okunacak metin.",
    )
    parser.add_argument(
        "--language",
        default="tr",
        help='Dil kodu (örn: "tr", "en", "de"...). Varsayılan: tr',
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="Çıktı ses dosyalarının yazılacağı klasör. Varsayılan: outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    user_id = args.user_id
    ref_wav = Path(args.ref_wav)
    if not ref_wav.exists():
        raise FileNotFoundError(f"Referans ses bulunamadı: {ref_wav}")

    out_dir = Path(args.out_dir) / f"user_{user_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "xtts_zero_shot_demo.wav"

    print(f"[INFO] Kullanıcı: {user_id}")
    print(f"[INFO] Referans ses: {ref_wav}")
    print(f"[INFO] Çıktı: {out_path}")

    engine = XttsEngine()
    engine.synthesize_to_file(
        text=args.text,
        speaker_wav=ref_wav,
        language=args.language,
        out_path=out_path,
    )

    print("[INFO] İşlem tamamlandı.")


if __name__ == "__main__":
    main()
