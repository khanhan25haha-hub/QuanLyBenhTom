from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIG_PATH


def get_datasets() -> dict[str, dict[str, Any]]:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle).get("datasets", {})


def model_display_name(model_id: str) -> str:
    return {
        "resnet18": "ResNet18",
        "mobilenet_v3_small": "MobileNetV3-Small",
        "efficientnet_b0": "EfficientNet-B0",
        "densenet121": "DenseNet121",
        "vgg16_bn": "VGG16-BN",
    }.get(model_id, model_id)


def find_checkpoints(dataset_id: str, model_root: Path) -> list[Path]:
    folder = model_root / dataset_id
    return sorted(folder.glob("*.pt")) if folder.exists() else []
