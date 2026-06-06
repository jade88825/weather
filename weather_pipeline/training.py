from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .config import Settings
from .constants import IMAGENET_MEAN, IMAGENET_STD, MODEL_ARCH, TARGET_CLASSES
from .data import build_train_and_val_loaders, build_train_samples, list_image_files
from .modeling import (
    ModelEMA,
    build_model,
    build_optimizer,
    forward_with_tta,
    optimizer_lr_text,
    set_backbone_trainable,
)
from .utils import compute_classification_metrics, save_json


def write_validation_artifacts(
    output_dir: Path,
    metrics: Dict[str, float],
    conf_matrix: np.ndarray,
    class_names: Sequence[str],
) -> None:
    metrics_path = output_dir / "best_val_metrics.json"
    matrix_csv_path = output_dir / "best_val_confusion_matrix.csv"
    save_json(metrics_path, metrics)

    with matrix_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_pred", *class_names])
        for class_name, row in zip(class_names, conf_matrix.tolist()):
            writer.writerow([class_name, *row])


def maybe_apply_mixup(
    images: torch.Tensor,
    labels: torch.Tensor,
    mixup_alpha: float,
    mixup_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if (
        mixup_alpha <= 0.0
        or mixup_prob <= 0.0
        or images.size(0) < 2
        or random.random() >= mixup_prob
    ):
        return images, labels, labels, 1.0

    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
    index = torch.randperm(images.size(0), device=images.device)
    mixed_images = images.mul(lam).add(images[index], alpha=1.0 - lam)
    return mixed_images, labels, labels[index], lam


def blended_accuracy(
    logits: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    lam: float,
) -> float:
    preds = logits.argmax(dim=1)
    if lam >= 1.0:
        return float((preds == labels_a).sum().item())
    correct_a = (preds == labels_a).sum().item()
    correct_b = (preds == labels_b).sum().item()
    return float(lam * correct_a + (1.0 - lam) * correct_b)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    mixup_alpha: float,
    mixup_prob: float,
    grad_clip_norm: float,
    ema: ModelEMA | None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0.0
    total_count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        images, labels_a, labels_b, lam = maybe_apply_mixup(
            images=images,
            labels=labels,
            mixup_alpha=mixup_alpha,
            mixup_prob=mixup_prob,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = lam * criterion(logits, labels_a) + (1.0 - lam) * criterion(logits, labels_b)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += blended_accuracy(logits, labels_a, labels_b, lam)
        total_count += batch_size

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_tta_hflip: bool,
    class_names: Sequence[str],
) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = forward_with_tta(model, images, use_tta_hflip)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    metrics: Dict[str, float] = {
        "loss": total_loss / max(total_count, 1),
        "acc": total_correct / max(total_count, 1),
    }
    classification_metrics, conf_matrix = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
    )
    metrics.update(classification_metrics)
    return metrics, conf_matrix


def run_training(settings: Settings, device: torch.device, matrix_mode: bool) -> Path:
    print("[Step] Start training...")
    samples = build_train_samples(settings.train_dir)
    print(f"[Info] Total training samples: {len(samples)}")

    raw_counts: Dict[str, int] = {}
    for folder in sorted(path.name for path in settings.train_dir.iterdir() if path.is_dir()):
        raw_counts[folder] = len(list_image_files(settings.train_dir / folder))
    print(f"[Info] Raw class counts: {raw_counts}")

    sky_crop = matrix_mode and settings.crop_sky_for_matrix_mode
    train_loader, val_loader = build_train_and_val_loaders(
        settings,
        samples,
        sky_crop,
        matrix_mode=matrix_mode,
    )
    if matrix_mode and settings.matrix_style_aug_prob > 0.0:
        print(
            f"[Info] Matrix-style augmentation enabled with prob={settings.matrix_style_aug_prob:.2f}."
        )

    model = build_model(
        num_classes=len(TARGET_CLASSES),
        use_pretrained=settings.use_pretrained,
        dropout_rate=settings.dropout_rate,
    ).to(device)
    pretrained_loaded = bool(getattr(model, "_pretrained_loaded", False))
    effective_train_backbone = settings.train_backbone
    if not pretrained_loaded and not effective_train_backbone:
        print("[Warn] Pretrained weights are unavailable; enabling full-backbone training.")
        effective_train_backbone = True

    freeze_backbone_epochs = (
        settings.freeze_backbone_epochs
        if effective_train_backbone and pretrained_loaded
        else 0
    )
    backbone_frozen = freeze_backbone_epochs > 0
    if effective_train_backbone:
        set_backbone_trainable(model, not backbone_frozen)
        if backbone_frozen:
            print(f"[Info] First {freeze_backbone_epochs} epochs train classifier head only, then unfreeze backbone.")
        else:
            print("[Info] Full backbone fine-tuning starts from epoch 1.")
    else:
        set_backbone_trainable(model, False)
        print("[Info] Training classifier head only for faster iterations.")

    criterion = nn.CrossEntropyLoss(label_smoothing=settings.label_smoothing)
    optimizer = build_optimizer(
        model=model,
        settings=settings,
        train_backbone=effective_train_backbone,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=settings.min_delta,
        min_lr=1e-6,
    )
    use_amp = settings.use_amp and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = ModelEMA(model, settings.ema_decay) if settings.ema_decay > 0 else None

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = settings.output_dir / "best_model.pt"
    history_path = settings.output_dir / "train_history.csv"
    history_json_path = settings.output_dir / "history.json"
    best_macro_f1 = -1.0
    best_epoch = 0
    best_conf_matrix = np.zeros((len(TARGET_CLASSES), len(TARGET_CLASSES)), dtype=int)
    best_metrics: Dict[str, float] = {}
    history_rows: List[List[str]] = []
    history_records: List[Dict[str, float | int | str]] = []
    epochs_without_improvement = 0
    min_epochs_before_stop = max(6, freeze_backbone_epochs + 2)

    for epoch in range(1, settings.epochs + 1):
        if backbone_frozen and epoch == freeze_backbone_epochs + 1:
            set_backbone_trainable(model, True)
            optimizer = build_optimizer(
                model=model,
                settings=settings,
                train_backbone=True,
            )
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=2,
                threshold=settings.min_delta,
                min_lr=1e-6,
            )
            backbone_frozen = False
            print("[Info] Backbone unfrozen; starting full-network fine-tuning.")

        phase = "head_only" if backbone_frozen or not effective_train_backbone else "full_finetune"
        current_mixup_prob = settings.mixup_prob
        if phase == "head_only":
            current_mixup_prob = 0.0
        elif (
            settings.mixup_disable_last_epochs > 0
            and epoch > settings.epochs - settings.mixup_disable_last_epochs
        ):
            current_mixup_prob = 0.0
        elif epoch > settings.epochs - max(4, settings.epochs // 4):
            current_mixup_prob *= 0.5
        lr_text = optimizer_lr_text(optimizer)
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            mixup_alpha=settings.mixup_alpha,
            mixup_prob=current_mixup_prob,
            grad_clip_norm=settings.grad_clip_norm,
            ema=ema,
        )
        eval_model = ema.ema if ema is not None else model
        metrics, conf_matrix = evaluate(
            model=eval_model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_tta_hflip=settings.use_tta_hflip,
            class_names=TARGET_CLASSES,
        )
        scheduler.step(metrics["macro_f1"])
        seconds = time.time() - start_time

        print(
            f"Epoch {epoch:02d}/{settings.epochs:02d} | "
            f"phase={phase} lr={lr_text} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={metrics['loss']:.4f} val_acc={metrics['acc']:.4f} "
            f"val_macro_f1={metrics['macro_f1']:.4f} | time={seconds:.1f}s"
        )

        history_rows.append(
            [
                str(epoch),
                phase,
                lr_text,
                f"{current_mixup_prob:.6f}",
                f"{train_loss:.6f}",
                f"{train_acc:.6f}",
                f"{metrics['loss']:.6f}",
                f"{metrics['acc']:.6f}",
                f"{metrics['macro_f1']:.6f}",
                f"{metrics['weighted_f1']:.6f}",
                f"{metrics['f1_sunny']:.6f}",
                f"{metrics['f1_cloudy']:.6f}",
                f"{metrics['f1_rainy']:.6f}",
                f"{metrics['f1_snowy']:.6f}",
                f"{seconds:.3f}",
            ]
        )
        history_records.append(
            {
                "epoch": epoch,
                "phase": phase,
                "lr": lr_text,
                "mixup_prob": current_mixup_prob,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": metrics["loss"],
                "val_acc": metrics["acc"],
                "val_macro_f1": metrics["macro_f1"],
                "val_weighted_f1": metrics["weighted_f1"],
                "f1_sunny": metrics["f1_sunny"],
                "f1_cloudy": metrics["f1_cloudy"],
                "f1_rainy": metrics["f1_rainy"],
                "f1_snowy": metrics["f1_snowy"],
                "seconds": seconds,
            }
        )

        improved = metrics["macro_f1"] > best_macro_f1 + settings.min_delta
        if improved:
            best_macro_f1 = metrics["macro_f1"]
            best_epoch = epoch
            best_conf_matrix = conf_matrix.copy()
            best_metrics = {
                "best_epoch": epoch,
                "best_macro_f1": metrics["macro_f1"],
                "best_val_acc": metrics["acc"],
                "best_val_loss": metrics["loss"],
                "best_val_weighted_f1": metrics["weighted_f1"],
                "f1_sunny": metrics["f1_sunny"],
                "f1_cloudy": metrics["f1_cloudy"],
                "f1_rainy": metrics["f1_rainy"],
                "f1_snowy": metrics["f1_snowy"],
            }
            model_to_save = ema.ema if ema is not None else model

            torch.save(
                {
                    "state_dict": model_to_save.state_dict(),
                    "model_arch": MODEL_ARCH,
                    "class_names": TARGET_CLASSES,
                    "image_size": settings.image_size,
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                    "best_macro_f1": best_macro_f1,
                    "best_epoch": best_epoch,
                    "dropout_rate": settings.dropout_rate,
                    "mixup_alpha": settings.mixup_alpha,
                    "mixup_prob": settings.mixup_prob,
                    "mixup_disable_last_epochs": settings.mixup_disable_last_epochs,
                    "ema_decay": settings.ema_decay,
                    "grad_clip_norm": settings.grad_clip_norm,
                    "train_backbone": effective_train_backbone,
                    "freeze_backbone_epochs": freeze_backbone_epochs,
                    "sky_crop": sky_crop,
                    "invert_matrix_to_rgb": settings.invert_matrix_to_rgb,
                    "use_tta_hflip": settings.use_tta_hflip,
                    "matrix_style_aug_prob": settings.matrix_style_aug_prob,
                },
                checkpoint_path,
            )
            if settings.save_confusion_matrix:
                write_validation_artifacts(
                    output_dir=settings.output_dir,
                    metrics=best_metrics,
                    conf_matrix=best_conf_matrix,
                    class_names=TARGET_CLASSES,
                )
            else:
                save_json(settings.output_dir / "best_val_metrics.json", best_metrics)
            epochs_without_improvement = 0
            print(f"[Info] Saved current best checkpoint: {checkpoint_path}")
        else:
            epochs_without_improvement += 1

        if (
            epoch >= min_epochs_before_stop
            and epochs_without_improvement >= settings.early_stopping_patience
        ):
            print(f"[Info] No significant Macro-F1 gain for {epochs_without_improvement} epochs; early stopping.")
            break

    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "epoch",
                "phase",
                "lr",
                "mixup_prob",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "val_macro_f1",
                "val_weighted_f1",
                "f1_sunny",
                "f1_cloudy",
                "f1_rainy",
                "f1_snowy",
                "seconds",
            ]
        )
        writer.writerows(history_rows)
    save_json(history_json_path, history_records)

    print(f"[Done] Best val Macro-F1 = {best_macro_f1:.4f} (epoch {best_epoch})")
    print(f"[Done] Training history saved to: {history_path}")
    return checkpoint_path
