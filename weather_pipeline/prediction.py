from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from .config import Settings
from .constants import IMAGENET_MEAN, IMAGENET_STD, SUBMIT_ID_MAP
from .data import PredictImageDataset, PredictMatrixDataset, canonical_label, list_image_files
from .modeling import build_model, checkpoint_is_supported, forward_with_tta, load_checkpoint
from .utils import dataloader_kwargs


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    class_names: Sequence[str],
    device: torch.device,
    use_tta_hflip: bool,
) -> List[List[str]]:
    model.eval()
    rows: List[List[str]] = []
    for images, sample_ids in loader:
        images = images.to(device, non_blocking=True)
        logits = forward_with_tta(model, images, use_tta_hflip)
        probs = torch.softmax(logits, dim=1)
        confidences, preds = probs.max(dim=1)
        for sample_id, pred_idx, confidence in zip(
            sample_ids, preds.cpu().tolist(), confidences.cpu().tolist()
        ):
            rows.append([str(sample_id), class_names[pred_idx], f"{confidence:.6f}"])
    return rows


def write_prediction_outputs(output_dir: Path, rows: Sequence[Sequence[str]]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_csv = output_dir / "predictions.csv"
    with predictions_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "prediction", "confidence"])
        writer.writerows(rows)

    detail_csv = output_dir / "predictions_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sample_id",
                "prediction_name",
                "confidence",
                "label_id",
            ]
        )
        for sample_id, prediction, confidence in rows:
            writer.writerow(
                [
                    sample_id,
                    prediction,
                    confidence,
                    SUBMIT_ID_MAP[prediction],
                ]
            )

    submit_csv = output_dir / "submit.csv"
    with submit_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "label"])
        for sample_id, prediction, _ in rows:
            writer.writerow([sample_id, SUBMIT_ID_MAP[prediction]])

    submit_txt = output_dir / "submit.txt"
    with submit_txt.open("w", encoding="utf-8") as file:
        for _, prediction, _ in rows:
            file.write(f"{SUBMIT_ID_MAP[prediction]}\n")

    return predictions_csv


def print_local_matrix_f1(
    predictions: Sequence[Sequence[str]],
    class_names: Sequence[str],
    label_path: Path,
) -> None:
    if not label_path.exists():
        return

    raw_labels = np.load(label_path, allow_pickle=False).astype(int).tolist()
    label_to_idx = {label: idx for idx, label in enumerate(class_names)}
    y_true: List[int] = []
    y_pred: List[int] = []
    skipped_labels: dict[int, int] = {}

    for index, row in enumerate(predictions):
        raw_label = int(raw_labels[index])
        true_name = canonical_label(str(raw_label))
        if true_name not in label_to_idx:
            skipped_labels[raw_label] = skipped_labels.get(raw_label, 0) + 1
            continue
        y_true.append(label_to_idx[true_name])
        y_pred.append(label_to_idx[row[1]])

    if skipped_labels:
        print(
            "[Warn] Skipped matrix labels outside configured 4 classes: "
            + ", ".join(f"{label}={count}" for label, count in sorted(skipped_labels.items()))
        )
    if y_true:
        print(
            f"[Info] Local matrix-test Macro-F1 "
            f"({len(y_true)} scored / {len(predictions)} total) = "
            f"{f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}"
        )


def run_prediction(settings: Settings, checkpoint_path: Path, device: torch.device) -> Path:
    print("[Step] Start prediction...")
    checkpoint = load_checkpoint(checkpoint_path)
    if not checkpoint_is_supported(checkpoint_path):
        raise RuntimeError("Legacy CNN checkpoint detected; it is not supported by the current pipeline.")
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint.get("image_size", settings.image_size))
    mean = checkpoint.get("mean", IMAGENET_MEAN)
    std = checkpoint.get("std", IMAGENET_STD)
    sky_crop = bool(checkpoint.get("sky_crop", False))
    invert_matrix_to_rgb = bool(checkpoint.get("invert_matrix_to_rgb", True))
    use_tta_hflip = bool(checkpoint.get("use_tta_hflip", False))

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    model = build_model(
        num_classes=len(class_names),
        use_pretrained=False,
        dropout_rate=float(checkpoint.get("dropout_rate", settings.dropout_rate)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    image_files = list_image_files(settings.test_dir) if settings.test_dir.exists() else []
    rows: List[List[str]]

    if image_files:
        dataset = PredictImageDataset(
            image_paths=image_files,
            transform=transform,
            test_root=settings.test_dir,
            sky_crop=sky_crop,
        )
        loader = DataLoader(
            dataset,
            batch_size=settings.batch_size,
            shuffle=False,
            **dataloader_kwargs(settings.num_workers),
        )
        rows = predict_loader(
            model=model,
            loader=loader,
            class_names=class_names,
            device=device,
            use_tta_hflip=use_tta_hflip,
        )
        print(f"[Info] Image test samples: {len(rows)}")
    else:
        matrix_path = settings.test_dir / "Matrices" / "Matricestrain_data.npy"
        if not matrix_path.exists():
            raise FileNotFoundError("No test images or Matricestrain_data.npy found under Test_data.")
        matrix_data = np.load(matrix_path, allow_pickle=False)
        dataset = PredictMatrixDataset(
            matrix_data=matrix_data,
            transform=transform,
            invert_to_rgb=invert_matrix_to_rgb,
        )
        loader = DataLoader(
            dataset,
            batch_size=settings.batch_size,
            shuffle=False,
            **dataloader_kwargs(settings.num_workers),
        )
        rows = predict_loader(
            model=model,
            loader=loader,
            class_names=class_names,
            device=device,
            use_tta_hflip=use_tta_hflip,
        )
        print(f"[Info] Matrix test samples: {len(rows)}")
        print_local_matrix_f1(
            predictions=rows,
            class_names=class_names,
            label_path=settings.test_dir / "Matrices" / "Matricestrain_label.npy",
        )

    predictions_csv = write_prediction_outputs(settings.output_dir, rows)
    print(f"[Done] Predictions saved to: {predictions_csv}")
    for row in rows[:10]:
        print(", ".join(row))
    return predictions_csv
