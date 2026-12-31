import time

from torch import nn
from torchvision import models


MODEL_IDS = (
    "resnet18",
    "mobilenet_v3_small",
    "efficientnet_b0",
    "densenet121",
    "vgg16_bn",
)


def _construct(builder, weights):
    if weights is None:
        return builder(weights=None)
    for attempt in range(3):
        try:
            return builder(weights=weights)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def build_model(model_id: str, num_classes: int, pretrained: bool = True, input_channels: int = 3) -> nn.Module:
    if num_classes < 2:
        raise ValueError("Bộ dữ liệu cần tối thiểu 2 lớp để huấn luyện phân loại.")

    if model_id == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = _construct(models.resnet18, weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_id == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = _construct(models.mobilenet_v3_small, weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif model_id == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = _construct(models.efficientnet_b0, weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif model_id == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = _construct(models.densenet121, weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_id == "vgg16_bn":
        weights = models.VGG16_BN_Weights.DEFAULT if pretrained else None
        model = _construct(models.vgg16_bn, weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Mô hình không được hỗ trợ: {model_id}")

    if input_channels not in (3, 4):
        raise ValueError("Chỉ hỗ trợ RGB hoặc RGB cộng mask tiền cảnh.")
    if input_channels == 4:
        import torch
        if model_id == "resnet18":
            parent, key = model, "conv1"
        elif model_id == "densenet121":
            parent, key = model.features, "conv0"
        elif model_id == "vgg16_bn":
            parent, key = model.features, "0"
        else:
            parent, key = model.features[0], "0"
        original = parent._modules[key]
        replacement = nn.Conv2d(4, original.out_channels, original.kernel_size,
                                original.stride, original.padding, bias=original.bias is not None)
        with torch.no_grad():
            replacement.weight[:, :3].copy_(original.weight)
            replacement.weight[:, 3:].zero_()
            if original.bias is not None:
                replacement.bias.copy_(original.bias)
        parent._modules[key] = replacement
    return model
