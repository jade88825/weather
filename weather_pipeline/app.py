from __future__ import annotations

import torch

from .config import load_settings
from .constants import ROOT
from .data import matrix_mode_enabled
from .modeling import checkpoint_is_supported
from .prediction import run_prediction
from .training import run_training
from .utils import configure_runtime, set_seed


def main() -> None:
    settings = load_settings()
    set_seed(settings.seed)

    print("==============================================")
    print("Weather Classification Pipeline (sunny / cloudy / rainy / snowy)")
    print(f"Workspace: {ROOT}")
    print("==============================================")
    print(f"[Info] Train dir: {settings.train_dir}")
    print(f"[Info] Test dir: {settings.test_dir}")
    print(f"[Info] Output dir: {settings.output_dir}")

    if not settings.train_dir.exists():
        raise FileNotFoundError(f"Train directory does not exist: {settings.train_dir}")
    if not settings.test_dir.exists():
        raise FileNotFoundError(f"Test directory does not exist: {settings.test_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_runtime(device)
    print(f"[Info] Device: {device}")

    matrix_mode = matrix_mode_enabled(settings)
    if matrix_mode:
        print("[Info] Matrix test mode detected; sky crop and matrix inversion are enabled.")
    else:
        print("[Info] Standard image train/predict flow is enabled.")

    existing_checkpoint = settings.output_dir / "best_model.pt"
    if (
        settings.reuse_model
        and existing_checkpoint.exists()
        and checkpoint_is_supported(existing_checkpoint)
    ):
        print(f"[Info] Reusing checkpoint: {existing_checkpoint}")
        checkpoint_path = existing_checkpoint
    else:
        if settings.reuse_model and existing_checkpoint.exists():
            print("[Warn] Existing checkpoint is incompatible with the current pipeline; retraining.")
        checkpoint_path = run_training(settings, device, matrix_mode)

    run_prediction(settings, checkpoint_path, device)
    print("==============================================")
    print("All done.")
    print("==============================================")
