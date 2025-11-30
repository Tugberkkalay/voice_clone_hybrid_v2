import subprocess
from pathlib import Path
from typing import Optional

from .config import RvcConfig


class RvcEngine:
    """
    Mangio-RVC-Fork ile ses dönüştürme (inference) wrapper'ı.
    """

    def __init__(self, config: RvcConfig):
        self.config = config

    def convert(
        self,
        model_path: Path,
        source_audio: Path,
        output_name: str,
        index_path: Optional[Path] = None,
        transposition: int = 0,
        f0_method: Optional[str] = None,
        crepe_hop_length: Optional[int] = None,
        harvest_median_filter: int = 3,
        post_resample_rate: int = 0,
        mix_volume_envelope: float = 1.0,
        feature_index_ratio: float = 0.78,
        protection_amount: float = 0.33,
    ) -> Path:
        """
        model_path: .pth dosyası (weights içinde olabilir ya da logs altındaki G_*.pth de olabilir)
        source_audio: input wav/mp3 vs. (Mangio ffmpeg üzerinden çoğunu destekliyor) :contentReference[oaicite:8]{index=8}
        output_name: audio-outputs/<output_name>
        index_path: logs/<model_name>/added.index (opsiyonel ama kaliteyi artırır)
        """
        f0_method = f0_method or self.config.f0_method
        crepe_hop_length = crepe_hop_length or self.config.crepe_hop_length

        # CLI infer arg yapısı (app.py'den): :contentReference[oaicite:9]{index=9}
        #   arg 1) model name with .pth in ./weights: mi-test.pth
        #   arg 2) source audio path
        #   arg 3) output file name to be placed in './audio-outputs'
        #   arg 4) feature index file path
        #   arg 5) speaker id: 0
        #   arg 6) transposition
        #   arg 7) f0 method
        #   arg 8) crepe hop length
        #   arg 9) harvest median filter radius
        #   arg 10) post resample rate
        #   arg 11) mix volume envelope
        #   arg 12) feature index ratio
        #   arg 13) Voiceless Consonant Protection
        #
        # Örnek:
        #   mi-test.pth saudio/Sidney.wav myTest.wav logs/mi-test/added.index 0 -2 harvest 160 3 0 1 0.95 0.33

        model_name = self._ensure_model_in_weights(model_path)
        index_arg = str(index_path) if index_path is not None else ""

        args = [
            str(model_name.name),
            str(source_audio),
            output_name,
            index_arg,
            "0",  # speaker_id
            str(transposition),
            f0_method,
            str(crepe_hop_length),
            str(harvest_median_filter),
            str(post_resample_rate),
            str(mix_volume_envelope),
            str(feature_index_ratio),
            str(protection_amount),
        ]

        command_string = " ".join(f'"{a}"' for a in args)

        code = f"""
from app import cli_infer
cli_infer("{command_string}")
"""

        subprocess.run(
            [self.config.python_executable, "-c", code],
            cwd=self.config.mangio_root,
            check=True,
        )

        output_path = self.config.mangio_root / "audio-outputs" / output_name
        return output_path

    def _ensure_model_in_weights(self, model_path: Path) -> Path:
        """
        Model weights/<name>.pth altında değilse, oraya kopyalayabiliriz.
        Şimdilik sadece path'i normalize ediyoruz, kopyalama opsiyonel.
        """
        model_path = model_path.resolve()
        if model_path.parent.name == "weights":
            return model_path

        weights_dir = self.config.weights_dir
        weights_dir.mkdir(parents=True, exist_ok=True)
        target = weights_dir / model_path.name
        if not target.exists():
            # Hard copy yerine ileride istersen symlink'e çevirebiliriz.
            target.write_bytes(model_path.read_bytes())
        return target
