from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class RvcConfig:
    """
    Configuration for calling Mangio-RVC-Fork from our hybrid project.
    """
    # Mangio-RVC-Fork ana repo dizini (RunPod container içinde de burası olacak)
    mangio_root: Path

    # Hangi python ile çağıracağımız (RunPod'da ayrı venv olabilir)
    python_executable: str = "python"

    # RVC model sample rate (Mangio: 32k, 40k, 48k destekli; v2 için 40k şart)
    sample_rate: str = "40k"  # '32k' | '40k' | '48k'

    # RVC versiyonu: v1 veya v2 (Mangio README'ine göre) :contentReference[oaicite:1]{index=1}
    version: str = "v2"

    # Pitch guidance (f0) kullanılacak mı
    use_pitch_guidance: bool = True

    # f0 extraction method: 'harvest', 'pm', 'crepe', 'crepe-tiny', 'hybrid[pm+crepe]' vs. :contentReference[oaicite:2]{index=2}
    f0_method: str = "harvest"

    # CREPE hop length (sadece crepe/hybrid için anlamlı)
    crepe_hop_length: int = 128

    # CPU thread sayısı (pre-process & feature extraction için)
    num_processes: int = 4

    # Training
    speaker_id: int = 0
    save_epoch_iteration: int = 10
    total_epoch: int = 200  # ilk denemeler için; sonra 500–1000'e çıkarırsın
    batch_size: int = 8

    # GPU slot string (örn: "0" veya "0-1" gibi)
    gpu_card_slot_numbers: str = "0"

    # Checkpoint kaydetme ayarları
    save_latest: bool = True
    cache_to_gpu: bool = True
    save_every_weight: bool = False

    # Opsiyonel: özel datasets klasörü (boşsa Mangio'nun kendi ./datasets dizini kullanılır)
    datasets_root: Optional[Path] = None

    def datasets_dir(self) -> Path:
        if self.datasets_root is not None:
            return self.datasets_root
        return self.mangio_root / "datasets"

    @property
    def logs_dir(self) -> Path:
        return self.mangio_root / "logs"

    @property
    def weights_dir(self) -> Path:
        return self.mangio_root / "weights"
