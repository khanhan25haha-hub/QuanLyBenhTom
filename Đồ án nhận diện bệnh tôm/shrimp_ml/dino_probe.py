"""Inference and approximate saliency for the frozen DINOv2 linear probe."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision import transforms

from .heatmap_focus import describe_focus
from .release import get_release, probe_run_root


PROBE_ID = "dinov2_linear_probe"
_ROOT = Path(__file__).resolve().parents[1]
PROBE_ROOT = _ROOT / "experiments" / get_release(_ROOT).get("probe_run_id", "dinov2_probe_2026-11-14")


def probe_root(dataset: str) -> Path:
    return probe_run_root(_ROOT, dataset)


TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def load_probe(head_path: Path, device: torch.device):
    cached_repo = _ROOT / "work/torch_cache/hub/facebookresearch_dinov2_main"
    cached_weights = _ROOT / "work/torch_cache/hub/checkpoints/dinov2_vits14_pretrain.pth"
    backbone = torch.hub.load(str(cached_repo), "dinov2_vits14", source="local", pretrained=False)
    backbone.load_state_dict(torch.load(cached_weights, map_location="cpu", weights_only=True))
    backbone.to(device).eval()
    with np.load(head_path, allow_pickle=False) as weights:
        head = {name: torch.as_tensor(weights[name].copy(), dtype=torch.float64, device=device)
                for name in ("coef", "intercept", "scaler_mean", "scaler_scale")}
        class_names = weights["class_names"].tolist()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone, head, class_names, head_path.parent.name


def _logits(features, head, count):
    scaled = (features - head["scaler_mean"]) / head["scaler_scale"]
    logits = F.linear(scaled, head["coef"], head["intercept"])
    if count == 2:
        return torch.cat((torch.zeros_like(logits), logits), dim=1)
    return logits


def predict_probe(image: Image.Image, predictor, device: torch.device):
    """Score the same released head without saliency work for batch/comparison."""
    backbone, head, class_names, dataset_id = predictor
    tensor = TRANSFORM(image.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(_logits(backbone(tensor).double(), head, len(class_names)), dim=1)[0].cpu().tolist()
    ranking = sorted(zip(class_names, probabilities), key=lambda pair: pair[1], reverse=True)
    return dict(dataset_id=dataset_id, model_id=PROBE_ID, prediction=ranking[0][0],
                confidence=ranking[0][1], probabilities=ranking, device=str(device), temperature=1.0)


def explain_probe(image: Image.Image, predictor, device: torch.device):
    backbone, head, class_names, dataset_id = predictor
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(device).requires_grad_(True)
    with torch.inference_mode():
        prediction_logits = _logits(backbone(tensor.detach()).double(), head, len(class_names))
        index = int(prediction_logits.argmax(dim=1).item())
        probabilities = torch.softmax(prediction_logits, dim=1)[0].cpu().tolist()
    with torch.enable_grad():
        logits = _logits(backbone(tensor).double(), head, len(class_names))
        # The binary logistic head uses logits [0, z]. Differentiating class
        # zero's constant logit produces an empty explanation. The margin is
        # -z for class zero and +z for class one, while probabilities stay intact.
        target_score = logits[0, index] - logits[0, 1 - index] if len(class_names) == 2 else logits[0, index]
        gradient = torch.autograd.grad(target_score, tensor)[0]
        heat = (gradient * tensor).abs().mean(dim=1, keepdim=True)
        heat = F.avg_pool2d(heat, kernel_size=11, stride=1, padding=5)
        heat = F.interpolate(heat, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
        maximum = float(heat.max().item())
        overlay = None
        focus = None
        if maximum > 1e-12:
            normalized = (heat / maximum).detach().cpu().numpy()
            focus = describe_focus(normalized)
            colors = (colormaps["jet"](normalized)[..., :3] * 255).astype(np.uint8)
            overlay = Image.blend(image.convert("RGB"), Image.fromarray(colors), 0.43)
    ranking = sorted(zip(class_names, probabilities), key=lambda pair: pair[1], reverse=True)
    return {
        "dataset_id": dataset_id, "model_id": PROBE_ID,
        "prediction": class_names[index], "confidence": probabilities[index],
        "probabilities": ranking, "device": str(device), "overlay": overlay,
        "temperature": 1.0, "heatmap_method": "gradient_input",
        "gradient_target": "predicted_class_margin" if len(class_names) == 2 else "predicted_class_logit",
        "heatmap_focus": focus,
    }
