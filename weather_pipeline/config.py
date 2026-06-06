from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .constants import ROOT


def parse_bool(text: str | None, default: bool) -> bool:
    if text is None:
        return default
    value = str(text).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    train_dir: Path
    test_dir: Path
    output_dir: Path
    seed: int
    epochs: int
    batch_size: int
    val_ratio: float
    image_size: int
    num_workers: int
    learning_rate: float
    weight_decay: float
    label_smoothing: float
    use_pretrained: bool
    use_amp: bool
    reuse_model: bool
    crop_sky_for_matrix_mode: bool
    invert_matrix_to_rgb: bool
    use_tta_hflip: bool
    train_backbone: bool
    freeze_backbone_epochs: int
    early_stopping_patience: int
    min_delta: float
    dropout_rate: float
    save_confusion_matrix: bool
    mixup_alpha: float
    mixup_prob: float
    mixup_disable_last_epochs: int
    ema_decay: float
    grad_clip_norm: float
    matrix_style_aug_prob: float


def load_settings() -> Settings:
    return Settings(
        train_dir=Path(os.environ.get("WEATHER_TRAIN_DIR", str(ROOT / "Data"))),
        test_dir=Path(os.environ.get("WEATHER_TEST_DIR", str(ROOT / "Test_data"))),
        output_dir=Path(os.environ.get("WEATHER_OUTPUT_DIR", str(ROOT / "result"))),
        seed=int(os.environ.get("WEATHER_SEED", "42")),
        epochs=int(os.environ.get("WEATHER_EPOCHS", "20")),
        batch_size=int(os.environ.get("WEATHER_BATCH_SIZE", "32")),
        val_ratio=float(os.environ.get("WEATHER_VAL_RATIO", "0.2")),
        image_size=int(os.environ.get("WEATHER_IMAGE_SIZE", "224")),
        num_workers=int(os.environ.get("WEATHER_NUM_WORKERS", "0")),
        learning_rate=float(os.environ.get("WEATHER_LR", "3e-4")),
        weight_decay=float(os.environ.get("WEATHER_WEIGHT_DECAY", "1e-4")),
        label_smoothing=float(os.environ.get("WEATHER_LABEL_SMOOTHING", "0.05")),
        use_pretrained=parse_bool(os.environ.get("WEATHER_USE_PRETRAINED"), True),
        use_amp=parse_bool(os.environ.get("WEATHER_USE_AMP"), True),
        reuse_model=parse_bool(os.environ.get("WEATHER_REUSE_MODEL"), False),
        crop_sky_for_matrix_mode=parse_bool(
            os.environ.get("WEATHER_COMPAT_SKY_CROP"), True
        ),
        invert_matrix_to_rgb=parse_bool(
            os.environ.get("WEATHER_INVERT_NPY_TO_RGB"), True
        ),
        use_tta_hflip=parse_bool(os.environ.get("WEATHER_TTA_HFLIP"), True),
        train_backbone=parse_bool(os.environ.get("WEATHER_TRAIN_BACKBONE"), True),
        freeze_backbone_epochs=int(os.environ.get("WEATHER_FREEZE_EPOCHS", "2")),
        early_stopping_patience=int(
            os.environ.get("WEATHER_EARLY_STOPPING_PATIENCE", "6")
        ),
        min_delta=float(os.environ.get("WEATHER_MIN_DELTA", "0.0005")),
        dropout_rate=float(os.environ.get("WEATHER_DROPOUT", "0.35")),
        save_confusion_matrix=parse_bool(
            os.environ.get("WEATHER_SAVE_CONFUSION_MATRIX"), True
        ),
        mixup_alpha=float(os.environ.get("WEATHER_MIXUP_ALPHA", "0.4")),
        mixup_prob=float(os.environ.get("WEATHER_MIXUP_PROB", "0.35")),
        mixup_disable_last_epochs=int(
            os.environ.get("WEATHER_MIXUP_DISABLE_LAST_EPOCHS", "3")
        ),
        ema_decay=float(os.environ.get("WEATHER_EMA_DECAY", "0.9995")),
        grad_clip_norm=float(os.environ.get("WEATHER_GRAD_CLIP_NORM", "1.0")),
        matrix_style_aug_prob=float(
            os.environ.get("WEATHER_MATRIX_STYLE_AUG_PROB", "0.4")
        ),
    )
