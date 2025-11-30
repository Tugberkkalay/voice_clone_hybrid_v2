from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "voice_clone_hybrid_v2 içindeki processed segmentleri "
            "Mangio-RVC-Fork ./datasets altına senkronize eder."
        )
    )

    parser.add_argument(
        "--user-id",
        required=True,
        help="Kullanıcı ID (örn: u001)",
    )
    parser.add_argument(
        "--mangio-root",
        required=True,
        help="Mangio-RVC-Fork ana klasör yolu (örn: /workspace/Mangio-RVC-Fork)",
    )
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="Mangio datasets altında kullanılacak dataset adı (örn: user_u001_v1)",
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Bizim projenin data kök klasörü. Varsayılan: data",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="Dosyalar kopyalansın mı yoksa symlink mi yapılsın? Varsayılan: copy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    user_id = args.user_id
    data_root = Path(args.data_root).resolve()
    mangio_root = Path(args.mangio_root).resolve()

    # Bizim segment klasörü
    clips_dir = data_root / "processed" / f"user_{user_id}" / "clips_48k"
    if not clips_dir.exists():
        raise FileNotFoundError(f"Segment klasörü bulunamadı: {clips_dir}")

    # Mangio datasets klasörü
    datasets_dir = mangio_root / "datasets"
    target_dataset_dir = datasets_dir / args.dataset_name

    target_dataset_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(clips_dir.glob("*.wav"))
    if not wav_files:
        print(f"[WARN] {clips_dir} altında wav dosyası bulunamadı.")
        return

    print(f"[INFO] Kullanıcı: {user_id}")
    print(f"[INFO] Kaynak segment klasörü: {clips_dir}")
    print(f"[INFO] Mangio datasets klasörü: {target_dataset_dir}")
    print(f"[INFO] Bulunan segment sayısı: {len(wav_files)}")
    print(f"[INFO] Kopyalama modu: {args.copy_mode}")

    for i, src in enumerate(wav_files):
        dst = target_dataset_dir / src.name
        if dst.exists():
            # Üstüne yazma: önce siliyoruz
            dst.unlink()

        if args.copy_mode == "copy":
            shutil.copy2(src, dst)
        else:
            # symlink
            dst.symlink_to(src)

    print("[INFO] Senkronizasyon tamamlandı.")


if __name__ == "__main__":
    main()
