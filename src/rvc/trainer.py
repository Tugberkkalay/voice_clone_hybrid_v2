import subprocess
from pathlib import Path
from typing import Optional

from .config import RvcConfig


class RvcTrainer:
    """
    Thin wrapper around Mangio-RVC-Fork CLI helpers.

    Temel pipeline:
      1) cli_pre_process   -> trainset_preprocess_pipeline_print (wav segment vs.)
      2) cli_extract_feature -> extract_f0_feature (Hubert + f0 cache)
      3) cli_train         -> asıl RVC model eğitimi
      4) cli_train_feature -> index (FAISS) eğitimi
    """

    def __init__(self, config: RvcConfig):
        self.config = config

    # ---------- public API ----------

    def train_user_voice(
        self,
        dataset_name: str,
        model_name: Optional[str] = None,
    ) -> dict:
        """
        dataset_name: ./datasets/<dataset_name> altında Mangio formatında wav'ler olmalı.
                      (Train öncesi kendi pipeline'ından buraya kopyalayacağız.)
        model_name  : logs/<model_name> altında RVC modeli oluşacak. Boşsa dataset_name kullanılır.
        """
        model_name = model_name or dataset_name

        # 1) Pre-process
        self._run_cli_function(
            func="pre_process",
            args=[
                model_name,
                str(self._dataset_dir(dataset_name)),
                self.config.sample_rate,
                str(self.config.num_processes),
            ],
        )

        # 2) Feature extraction
        # cli_extract_feature args:
        #   0: model_name
        #   1: gpus (örn: "0" veya "0-1")
        #   2: num_processes
        #   3: has_pitch_guidance (1/0)
        #   4: f0_method
        #   5: crepe_hop_length
        #   6: version ("v1" / "v2") :contentReference[oaicite:3]{index=3}
        self._run_cli_function(
            func="extract_feature",
            args=[
                model_name,
                self.config.gpu_card_slot_numbers,
                str(self.config.num_processes),
                "1" if self.config.use_pitch_guidance else "0",
                self.config.f0_method,
                str(self.config.crepe_hop_length),
                self.config.version,
            ],
        )

        # 3) Train model
        # cli_train args:
        #   0: model_name
        #   1: sample_rate ("32k"/"40k"/"48k")
        #   2: has_pitch_guidance (1/0)
        #   3: speaker_id
        #   4: save_epoch_iteration
        #   5: total_epoch
        #   6: batch_size
        #   7: gpu_card_slot_numbers ("0" / "0-1")
        #   8: if_save_latest (1/0)
        #   9: if_cache_gpu (1/0)
        #  10: if_save_every_weight (1/0)
        #  11: version ("v1"/"v2") :contentReference[oaicite:4]{index=4}
        self._run_cli_function(
            func="train",
            args=[
                model_name,
                self.config.sample_rate,
                "1" if self.config.use_pitch_guidance else "0",
                str(self.config.speaker_id),
                str(self.config.save_epoch_iteration),
                str(self.config.total_epoch),
                str(self.config.batch_size),
                self.config.gpu_card_slot_numbers,
                "1" if self.config.save_latest else "0",
                "1" if self.config.cache_to_gpu else "0",
                "1" if self.config.save_every_weight else "0",
                self.config.version,
            ],
        )

        # 4) Train feature index (FAISS)
        # cli_train_feature args:
        #   0: model_name
        #   1: version ("v1"/"v2") :contentReference[oaicite:5]{index=5}
        self._run_cli_function(
            func="train_feature",
            args=[
                model_name,
                self.config.version,
            ],
        )

        # Eğitilen checkpoint ve index path'ini geriye döndürelim
        ckpt_path = self._guess_checkpoint_path(model_name)
        index_path = self._guess_index_path(model_name)

        return {
            "model_name": model_name,
            "ckpt_path": ckpt_path,
            "index_path": index_path,
        }

    # ---------- internal helpers ----------

    def _dataset_dir(self, dataset_name: str) -> Path:
        return self.config.datasets_dir() / dataset_name

    def _run_cli_function(self, func: str, args: list[str]) -> None:
        """
        app.py içindeki CLI helper'ları python -c ile çağırıyoruz.
        Fonksiyon isimleri Paolify & Mangio ortak: cli_pre_process, cli_extract_feature, cli_train, cli_train_feature. :contentReference[oaicite:6]{index=6}
        """
        func_map = {
            "pre_process": "cli_pre_process",
            "extract_feature": "cli_extract_feature",
            "train": "cli_train",
            "train_feature": "cli_train_feature",
        }
        if func not in func_map:
            raise ValueError(f"Unknown CLI function: {func}")

        cli_func_name = func_map[func]
        command_string = "|".join(args)

        code = f"""
import sys
from app import {cli_func_name}
{cli_func_name}("{command_string}")
"""

        subprocess.run(
            [self.config.python_executable, "-c", code],
            cwd=self.config.mangio_root,
            check=True,
        )

    def _guess_checkpoint_path(self, model_name: str) -> Optional[str]:
        """
        Mangio varsayılanı:
          logs/<model_name>/G_<epoch>.pth
        Biz şimdilik en son epoch'u bilmiyoruz; ilk G_*.pth için basit bir tahmin yapıyoruz.
        """
        logs_dir = self.config.logs_dir / model_name
        if not logs_dir.exists():
            return None
        candidates = sorted(logs_dir.glob("G_*.pth"))
        return str(candidates[-1]) if candidates else None

    def _guess_index_path(self, model_name: str) -> Optional[str]:
        """
        FAISS index: logs/<model_name>/added.index gibi bir isimle oluşuyor. :contentReference[oaicite:7]{index=7}
        """
        logs_dir = self.config.logs_dir / model_name
        if not logs_dir.exists():
            return None
        for pattern in ["*added*.index", "*.index"]:
            candidates = sorted(logs_dir.glob(pattern))
            if candidates:
                return str(candidates[-1])
        return None
