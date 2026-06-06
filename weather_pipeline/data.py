from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import Settings
from .constants import (
    IMAGE_EXTENSIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RAW_LABEL_MAP,
    RESAMPLE_BILINEAR,
    TARGET_CLASSES,
)
from .utils import dataloader_kwargs


def canonical_label(name: str) -> str:
    return RAW_LABEL_MAP.get(str(name).strip().lower(), str(name).strip().lower())


def list_image_files(folder: Path) -> List[Path]:
    files: List[Path] = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(path)
    return sorted(files)


def sum_edge_energy(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float(np.abs(np.diff(gray, axis=1)).sum() + np.abs(np.diff(gray, axis=0)).sum())


def crop_sky_region(image: Image.Image, base_size: int = 400) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    if width == 0 or height == 0:
        return image

    if width >= height:
        new_height = base_size
        scale = new_height / float(height)
        new_width = max(base_size, int(round(width * scale)))
        resized = image.resize((new_width, new_height), RESAMPLE_BILINEAR)
        gray = np.asarray(resized.convert("L"), dtype=np.float32)
        top_half = gray[: max(new_height // 2, 1), :]
        mid = max(top_half.shape[1] // 2, 1)
        left_score = sum_edge_energy(top_half[:, :mid])
        right_score = sum_edge_energy(top_half[:, mid:])
        if right_score > left_score:
            return resized.crop((0, 0, base_size, new_height))
        return resized.crop((new_width - base_size, 0, new_width, new_height))

    new_width = base_size
    scale = new_width / float(width)
    new_height = max(base_size, int(round(height * scale)))
    resized = image.resize((new_width, new_height), RESAMPLE_BILINEAR)
    return resized.crop((0, 0, new_width, base_size))


def build_train_samples(data_dir: Path) -> List[Tuple[Path, int]]:
    label_to_idx = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
    class_folders = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not class_folders:
        raise FileNotFoundError(f"No training class folders found under {data_dir}.")

    samples: List[Tuple[Path, int]] = []
    ignored: List[str] = []
    for folder in class_folders:
        label = canonical_label(folder.name)
        if label not in label_to_idx:
            ignored.append(folder.name)
            continue
        for image_path in list_image_files(folder):
            samples.append((image_path, label_to_idx[label]))

    if not samples:
        raise RuntimeError("Training samples are empty. Please check the Data directory structure.")
    if ignored:
        print(f"[Info] Ignored non-target class folders: {', '.join(ignored)}")
    return samples


class TrainDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        transform: transforms.Compose,
        sky_crop: bool,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform
        self.sky_crop = sky_crop

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[object, int]:
        path, label = self.samples[idx]
        with Image.open(path) as pil_image:
            image = ImageOps.exif_transpose(pil_image).convert("RGB")
        if self.sky_crop:
            image = crop_sky_region(image)
        return self.transform(image), label


class PredictImageDataset(Dataset):
    def __init__(
        self,
        image_paths: Sequence[Path],
        transform: transforms.Compose,
        test_root: Path,
        sky_crop: bool,
    ) -> None:
        self.image_paths = list(image_paths)
        self.transform = transform
        self.test_root = test_root
        self.sky_crop = sky_crop

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[object, str]:
        path = self.image_paths[idx]
        with Image.open(path) as pil_image:
            image = ImageOps.exif_transpose(pil_image).convert("RGB")
        if self.sky_crop:
            image = crop_sky_region(image)
        try:
            sample_id = str(path.relative_to(self.test_root))
        except Exception:
            sample_id = path.name
        return self.transform(image), sample_id


class PredictMatrixDataset(Dataset):
    def __init__(
        self,
        matrix_data: np.ndarray,
        transform: transforms.Compose,
        invert_to_rgb: bool,
    ) -> None:
        self.matrix_data = matrix_data
        self.transform = transform
        self.invert_to_rgb = invert_to_rgb

    def __len__(self) -> int:
        return len(self.matrix_data)

    def __getitem__(self, idx: int) -> Tuple[object, str]:
        array = np.asarray(self.matrix_data[idx])
        if array.dtype != np.uint8:
            if array.max() <= 1.0:
                array = (array * 255.0).clip(0, 255).astype(np.uint8)
            else:
                array = array.clip(0, 255).astype(np.uint8)
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        image = Image.fromarray(array).convert("RGB")
        if self.invert_to_rgb:
            image = ImageOps.invert(image)
        return self.transform(image), f"npy_index_{idx}"


class MatrixStyleAugment:
    def __init__(self, prob: float, min_size: int = 84, max_size: int = 128) -> None:
        self.prob = prob
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.prob <= 0.0 or random.random() >= self.prob:
            return image

        image = image.convert("RGB")
        width, height = image.size
        low_res_size = random.randint(self.min_size, self.max_size)

        if random.random() < 0.7:
            image = ImageOps.autocontrast(image)
        if random.random() < 0.35:
            image = ImageOps.equalize(image)
        if random.random() < 0.3:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))

        image = image.resize((low_res_size, low_res_size), RESAMPLE_BILINEAR)
        image = image.resize((width, height), RESAMPLE_BILINEAR)
        return image


def build_train_transform(
    image_size: int,
    matrix_mode: bool,
    matrix_style_aug_prob: float,
) -> transforms.Compose:
    transform_steps: List[object] = [
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.7, 1.0),
            ratio=(0.85, 1.15),
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply(
            [transforms.ColorJitter(0.25, 0.25, 0.2, 0.08)],
            p=0.8,
        ),
        transforms.RandomAffine(
            degrees=8,
            translate=(0.08, 0.08),
            scale=(0.92, 1.08),
            shear=(-6, 6),
        ),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
    ]

    if matrix_mode and matrix_style_aug_prob > 0.0:
        transform_steps.append(MatrixStyleAugment(prob=matrix_style_aug_prob))

    transform_steps.extend(
        [
            transforms.RandomAutocontrast(p=0.15),
            transforms.ToTensor(),
            transforms.RandomErasing(
                p=0.15,
                scale=(0.02, 0.12),
                ratio=(0.3, 3.3),
                value="random",
            ),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(transform_steps)


def build_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def matrix_mode_enabled(settings: Settings) -> bool:
    return not list_image_files(settings.test_dir) and (
        settings.test_dir / "Matrices" / "Matricestrain_data.npy"
    ).exists()


def build_train_and_val_loaders(
    settings: Settings,
    samples: Sequence[Tuple[Path, int]],
    sky_crop: bool,
    matrix_mode: bool,
) -> Tuple[DataLoader, DataLoader]:
    labels = [label for _, label in samples]
    train_samples, val_samples = train_test_split(
        list(samples),
        test_size=settings.val_ratio,
        random_state=settings.seed,
        stratify=labels,
    )
    print(f"[Info] Train samples: {len(train_samples)}, val samples: {len(val_samples)}")

    train_dataset = TrainDataset(
        train_samples,
        build_train_transform(
            settings.image_size,
            matrix_mode=matrix_mode,
            matrix_style_aug_prob=settings.matrix_style_aug_prob,
        ),
        sky_crop=sky_crop,
    )
    val_dataset = TrainDataset(
        val_samples, build_eval_transform(settings.image_size), sky_crop=sky_crop
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=settings.batch_size,
        shuffle=True,
        **dataloader_kwargs(settings.num_workers),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        **dataloader_kwargs(settings.num_workers),
    )
    return train_loader, val_loader
