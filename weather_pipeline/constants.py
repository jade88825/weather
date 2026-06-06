from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_CLASSES = ["cloudy", "sunny", "rainy", "snowy"]
MODEL_ARCH = "efficientnet_b0"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUBMIT_ID_MAP = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
RAW_LABEL_MAP = {
    "0": "cloudy",
    "1": "sunny",
    "2": "rainy",
    "3": "snowy",
    "cloudy": "cloudy",
    "sunny": "sunny",
    "rainy": "rainy",
    "snowy": "snowy",
    "clear": "sunny",
    "overcast": "cloudy",
    "cloud": "cloudy",
    "sun": "sunny",
    "rain": "rainy",
    "snow": "snowy",
}
RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
