from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
from TTS.api import TTS


class XttsEngine:
    """
    Coqui XTTS v2 tabanlı TTS + voice cloning engine.
    Zero-shot modda çalışır, ileride fine-tune checkpoint'i de destekleyeceğiz.
    """

    def __init__(
        self,
        model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        checkpoint_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        :param model_name: HuggingFace / Coqui model ismi.
        :param checkpoint_dir: Özel fine-tune checkpoint klasörü (opsiyonel).
        :param device: "cuda" / "cpu" (None ise otomatik seçer).
        """
        self.model_name = model_name
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._tts: Optional[TTS] = None

    def _load_model(self) -> None:
        """
        XTTS modelini yükler. Lazy-load çalışır.
        """
        if self._tts is not None:
            return

        # TODO: ileride checkpoint_dir üzerinden custom checkpoint yüklemesini ekleyebiliriz.
        self._tts = TTS(self.model_name).to(self.device)

    def synthesize_to_file(
        self,
        text: str,
        speaker_wav: Union[str, Path],
        language: str,
        out_path: Union[str, Path],
    ) -> Path:
        """
        Verilen text'i, referans speaker_wav kullanarak belirtilen dile göre seslendirir.
        Zero-shot voice cloning için uygundur.

        :param text: Okunacak metin.
        :param speaker_wav: Referans ses dosyası (ör: 3–10 sn, 16+ kHz).
        :param language: Dil kodu (ör: "tr", "en", "de"...).
        :param out_path: Çıktı wav dosya yolu.
        :return: out_path (Path)
        """
        self._load_model()

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        assert self._tts is not None  # type: ignore

        self._tts.tts_to_file(
            text=text,
            speaker_wav=str(speaker_wav),
            language=language,
            file_path=str(out_path),
        )

        return out_path
