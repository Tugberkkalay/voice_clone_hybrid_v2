from __future__ import annotations

from pathlib import Path
from typing import Union


class RvcEngine:
    """
    RVC (Retrieval-based Voice Conversion) engine interface.

    Not: Bu sınıf şu anda sadece iskelet.
    Gerçek RVC çekirdeği (model yükleme, f0 extraction, vs.)
    third_party'den entegre edilecek.
    """

    def __init__(self, model_dir: Union[str, Path]) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"RVC model klasörü bulunamadı: {self.model_dir}")

        # TODO: Buraya RVC çekirdeğine özgü model yükleme kodu gelecek.
        # Örn: config load + model.pth + index.
        # Şimdilik sadece iskelet bırakıyoruz.
        raise NotImplementedError(
            "RvcEngine henüz implemente edilmedi. "
            "RVC core entegrasyonu üçüncü aşamada eklenecek."
        )

    def convert(
        self,
        source_wav: Union[str, Path],
        out_path: Union[str, Path],
        pitch_shift: float = 0.0,
        f0_method: str = "rmvpe",
    ) -> Path:
        """
        Kaynak sesi (source_wav) bu engine'e bağlı kullanıcı modeline çevirir.

        :return: out_path
        """
        raise NotImplementedError("RVC convert fonksiyonu henüz implemente edilmedi.")
