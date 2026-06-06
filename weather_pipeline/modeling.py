from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .config import Settings
from .constants import MODEL_ARCH, TARGET_CLASSES


def build_model(num_classes: int, use_pretrained: bool, dropout_rate: float) -> nn.Module:
    pretrained_loaded = False
    if use_pretrained:
        try:
            model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            pretrained_loaded = True
            print("[Info] Using EfficientNet-B0 pretrained weights.")
        except Exception as exc:
            print(f"[Warn] Failed to load pretrained weights; falling back to random init: {exc}")
            model = efficientnet_b0(weights=None)
    else:
        model = efficientnet_b0(weights=None)
        print("[Info] Using randomly initialized EfficientNet-B0.")

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    setattr(model, "_pretrained_loaded", pretrained_loaded)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


def build_optimizer(model: nn.Module, settings: Settings, train_backbone: bool) -> AdamW:
    classifier_params = [
        parameter for parameter in model.classifier.parameters() if parameter.requires_grad
    ]
    backbone_params = [
        parameter for parameter in model.features.parameters() if parameter.requires_grad
    ]
    if not train_backbone or not backbone_params:
        return AdamW(
            classifier_params,
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )

    return AdamW(
        [
            {
                "params": classifier_params,
                "lr": settings.learning_rate,
                "weight_decay": settings.weight_decay,
            },
            {
                "params": backbone_params,
                "lr": settings.learning_rate * 0.3,
                "weight_decay": settings.weight_decay,
            },
        ]
    )


def optimizer_lr_text(optimizer: torch.optim.Optimizer) -> str:
    lr_values = [group["lr"] for group in optimizer.param_groups]
    return "/".join(f"{value:.2e}" for value in lr_values)


def forward_with_tta(model: nn.Module, images: torch.Tensor, use_tta_hflip: bool) -> torch.Tensor:
    logits = model(images)
    if use_tta_hflip:
        logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
    return logits


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_state = self.ema.state_dict()
        model_state = model.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if not torch.is_floating_point(ema_value):
                ema_value.copy_(model_value)
                continue
            ema_value.mul_(self.decay).add_(model_value, alpha=1.0 - self.decay)


def load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location="cpu")


def checkpoint_is_supported(checkpoint_path: Path) -> bool:
    if not checkpoint_path.exists():
        return False
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint.get("model_arch") == MODEL_ARCH:
        if checkpoint.get("class_names") != TARGET_CLASSES:
            return False
        return True
    return checkpoint.get("model_name", MODEL_ARCH) != "legacy_cnn"
