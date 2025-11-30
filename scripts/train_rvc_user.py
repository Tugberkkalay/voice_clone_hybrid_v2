import argparse
from pathlib import Path
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.rvc.config import RvcConfig
from src.rvc.trainer import RvcTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an RVC voice model for a single user using Mangio-RVC-Fork."
    )
    parser.add_argument(
        "--mangio-root",
        type=str,
        required=True,
        help="Path to Mangio-RVC-Fork root directory (inside RunPod or local).",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="Dataset folder name under ./datasets inside Mangio repo.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Model name (logs/<model-name>). Default: same as dataset-name.",
    )
    parser.add_argument(
        "--python-exe",
        type=str,
        default="python",
        help="Python executable for the Mangio env (e.g. /opt/conda/envs/rvc/bin/python).",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help='GPU slot string for Mangio (e.g. "0" or "0-1").',
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Total epochs to train.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = RvcConfig(
        mangio_root=Path(args.mangio_root).resolve(),
        python_executable=args.python_exe,
        gpu_card_slot_numbers=args.gpu,
        total_epoch=args.epochs,
        batch_size=args.batch_size,
    )

    trainer = RvcTrainer(cfg)

    result = trainer.train_user_voice(
        dataset_name=args.dataset_name,
        model_name=args.model_name,
    )

    print("=== Training finished ===")
    print(f"Model name : {result['model_name']}")
    print(f"Checkpoint : {result['ckpt_path']}")
    print(f"Index path : {result['index_path']}")


if __name__ == "__main__":
    main()
