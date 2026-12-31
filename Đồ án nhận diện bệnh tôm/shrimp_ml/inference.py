from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from .data import build_transforms
from .heatmap_focus import describe_focus
from .model_zoo import build_model


def _tf32_operand(value):
    """TF32-style rounding (round to nearest, ties to even), retaining FP32 range and gradients."""
    bits = value.detach().contiguous().view(torch.int32)
    rounded = ((bits + 0xfff + ((bits >> 13) & 1)) & -8192).view(torch.float32)
    return value + (rounded - value).detach() if value.requires_grad else rounded


class _CpuPointwise(torch.nn.Conv2d):
    """Approximate tensor-core operand precision with FP32 accumulation."""
    def forward(self, x):
        return F.conv2d(_tf32_operand(x), _tf32_operand(self.weight), self.bias,
                        self.stride, self.padding, self.dilation, self.groups)


def _cpu_pointwise_layers(model):
    for layer in model.modules():
        if (type(layer) is torch.nn.Conv2d and layer.groups == 1
                and layer.kernel_size == (1, 1)
                # Match the 224px EfficientNet-B0 CUDA reference at batch 4/8.
                # The first projection and the narrow SE expansion use FP32.
                and (layer.in_channels, layer.out_channels) not in {(32, 16), (4, 96)}):
            layer.__class__ = _CpuPointwise


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.pop("state_dict")
    model = build_model(
        checkpoint["model_id"],
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
        input_channels=checkpoint.get("input_channels", 3),
    )
    model.load_state_dict(state_dict)
    del state_dict
    model.to(device)
    model.eval()
    if torch.device(device).type == "cpu" and checkpoint["model_id"] == "efficientnet_b0":
        _cpu_pointwise_layers(model)
    _, eval_transform = build_transforms(checkpoint.get("image_size", 224))
    if checkpoint.get("input_policy") == "rgb_foreground_mask_v1":
        from .pixel_regions import PixelTransform
        eval_transform = PixelTransform(False)
    return model, checkpoint, eval_transform


def predict_loaded(image: Image.Image, predictor, device: torch.device):
    model, checkpoint, transform = predictor
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    temperature = max(float(checkpoint.get("temperature", 1.0)), 1.0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor) / temperature, dim=1)[0].cpu().tolist()
    ranking = sorted(
        zip(checkpoint["class_names"], probabilities), key=lambda item: item[1], reverse=True
    )
    return {
        "dataset_id": checkpoint["dataset_id"],
        "model_id": checkpoint["model_id"],
        "prediction": ranking[0][0],
        "confidence": ranking[0][1],
        "probabilities": ranking,
        "device": str(device),
        "temperature": temperature,
    }


def predict(image: Image.Image, checkpoint_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = load_checkpoint(checkpoint_path, device)
    return predict_loaded(image, predictor, device)


def explain_loaded(image: Image.Image, predictor, device: torch.device):
    """Return class scores and a Grad-CAM overlay for the predicted class."""
    model, checkpoint, transform = predictor
    temperature = max(float(checkpoint.get("temperature", 1.0)), 1.0)
    target = next((m for m in reversed(list(model.modules())) if isinstance(m, torch.nn.Conv2d)), None)
    if target is None:
        raise ValueError("Mô hình không có lớp tích chập để tạo bản đồ nhiệt.")
    captured = []
    hook = target.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        with torch.enable_grad():
            tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            logits = model(tensor)
            index = int(logits.argmax(dim=1).item())
            probabilities = torch.softmax(logits.detach() / temperature, dim=1)[0].cpu().tolist()
            activation = captured[-1]
            target_score = logits[0, index] - logits[0, 1 - index] if logits.shape[1] == 2 else logits[0, index]
            gradient = torch.autograd.grad(target_score, activation)[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
            maximum = float(cam.max().item())
            focus = None
            if maximum <= 1e-12:
                overlay = None
            else:
                heat = (cam / maximum).detach().cpu().numpy()
                focus = describe_focus(heat)
                colors = (colormaps["jet"](heat)[..., :3] * 255).astype(np.uint8)
                overlay = Image.blend(image.convert("RGB"), Image.fromarray(colors), 0.43)
    finally:
        hook.remove()
    ranking = sorted(zip(checkpoint["class_names"], probabilities), key=lambda item: item[1], reverse=True)
    return {"dataset_id": checkpoint["dataset_id"], "model_id": checkpoint["model_id"],
            "prediction": checkpoint["class_names"][index], "confidence": probabilities[index],
            "probabilities": ranking, "device": str(device), "overlay": overlay,
            "temperature": temperature, "heatmap_focus": focus,
            "heatmap_method": "grad_cam"}
