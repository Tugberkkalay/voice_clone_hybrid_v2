from __future__ import annotations

from pathlib import Path
from typing import Union, Optional


class RvcTrainer:
    """
    RVC için eğitim interface'i.
    Burada amaç: dışarıdaki scriptlerden tek bir yerden çağırmak.

    Gerçek eğitim prosedürü, RVC resmi repo'su ile entegre edildiğinde
    burada doldurulacak.
    """

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        output_dir: Union[str, Path],
        sr: int = 48000,
        gpu_index: int = 0,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.sr = sr
        self.gpu_index = gpu_index

        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset klasörü bulunamadı: {self.dataset_dir}")

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        num_epochs: int = 100,
        batch_size: int = 8,
        save_every: int = 10,
        base_model_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Eğitim işini başlatır. Şimdilik henüz implemente edilmedi.

        :return: Eğitilmiş model dosyasının bulunduğu klasör (Path)
        """
        raise NotImplementedError(
            "RVC training henüz implemente edilmedi. "
            "RunPod üzerinde RVC core entegre edildiğinde doldurulacak."
        )
