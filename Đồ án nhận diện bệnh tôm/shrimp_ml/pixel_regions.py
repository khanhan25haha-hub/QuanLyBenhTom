"""Deterministic foreground estimation and descriptive pixel measurements.

GrabCut estimates foreground; HSV rules describe colour, never disease labels.
No class labels, disease boxes, validation statistics or test labels are used.
"""
from functools import lru_cache
from pathlib import Path
import io
import threading

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from .data import IMAGENET_MEAN, IMAGENET_STD

POLICY = "rgb_foreground_mask_v1"
SIZE = 224
_LOCK = threading.Lock()
cv2.setNumThreads(1)
COLOURS = {"bright": (34, 218, 240), "red": (255, 94, 154), "dark": (255, 190, 65)}
LABELS = {"bright": "Vùng sáng nổi bật", "red": "Vùng có sắc đỏ", "dark": "Vùng tối"}


def foreground(image, roi=None):
    rgb = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)).copy()
    x1, y1, x2, y2 = roi or (.04, .04, .96, .96)
    x1, y1 = max(0, int(x1 * SIZE)), max(0, int(y1 * SIZE))
    x2, y2 = min(SIZE, int(x2 * SIZE)), min(SIZE, int(y2 * SIZE))
    if x2 - x1 < 8 or y2 - y1 < 8:
        raise ValueError("Vùng quan sát phải rộng và cao ít nhất 8 điểm ảnh phân tích.")
    # Keep a definite background border even for a full-image selection.
    x1, y1, x2, y2 = max(1, x1), max(1, y1), min(SIZE - 1, x2), min(SIZE - 1, y2)
    rectangle = (x1, y1, x2 - x1, y2 - y1)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    error = ""
    try:
        with _LOCK:
            cv2.setRNGSeed(20261125)
            cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, rectangle, bg, fg, 2, cv2.GC_INIT_WITH_RECT)
        binary = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    except cv2.error:
        binary = np.zeros((SIZE, SIZE), np.uint8)
        error = "GrabCut không tách được tiền cảnh."
    fraction = float(binary.mean())
    valid = .02 <= fraction <= .92
    if not valid:
        # Neutral fallback for classifier input, preserving every RGB pixel.
        # It must never be reported as a verified shrimp outline.
        binary = np.ones((SIZE, SIZE), np.uint8)
        error = error or "Tiền cảnh quá nhỏ hoặc chiếm gần toàn ảnh; cần chỉnh vùng quan sát."
    return rgb, binary, {"valid_estimate": valid, "foreground_fraction_before_fallback": fraction,
                          "warning": error, "method": "GrabCut rectangle, 2 iterations; estimated foreground",
                          "analysis_width": SIZE, "analysis_height": SIZE, "ground_truth_mask": False}


def _components(binary, minimum=3, maximum=None):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    keep = np.zeros_like(binary, dtype=np.uint8)
    components = 0
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area >= minimum and (maximum is None or area <= maximum):
            keep[labels == index] = 1
            components += 1
    return keep, components


def remove_background(image, roi=None):
    rgb, mask, quality = foreground(image, roi)
    visible_mask = mask if quality["valid_estimate"] else np.zeros_like(mask)
    rgba = np.dstack([rgb, visible_mask * 255])
    cutout = Image.fromarray(rgba).resize(image.size, Image.Resampling.NEAREST)
    return {"rgb": rgb, "mask_array": mask, "quality": quality, "cutout": cutout,
            "mask": Image.fromarray(visible_mask * 255),
            "background_removed": quality["valid_estimate"]}


def colour_regions(rgb, mask):
    # Zero background before measuring. Use a foreground-normalised local mean
    # so bright/dark background cannot create artificial contrast at the edge.
    isolated = rgb.copy()
    isolated[mask == 0] = 0
    hsv = cv2.cvtColor(isolated, cv2.COLOR_RGB2HSV)
    hue, saturation, value = [hsv[:, :, i] for i in range(3)]
    support = mask.astype(np.float32)
    smooth_support = cv2.GaussianBlur(support, (15, 15), 0)
    local_value = cv2.GaussianBlur(value.astype(np.float32) * support, (15, 15), 0) / np.maximum(smooth_support, 1e-6)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    white = (saturation < 75) & (value > 165) & (value.astype(np.float32) - local_value > 12)
    red = ((hue <= 10) | (hue >= 170)) & (saturation >= 75) & (value >= 65)
    dark = value < 65
    masks, rows = {}, []
    denominator = int(mask.sum())
    for name, candidate in [("bright", white), ("red", red), ("dark", dark)]:
        cleaned, components = _components(candidate & interior.astype(bool), maximum=max(4, int(denominator * .08)) if name == "bright" else None)
        masks[name] = cleaned
        count = int(cleaned.sum())
        rows.append({"kind": name, "label": LABELS[name], "pixels": count, "components": components,
                     "percent_of_estimated_foreground": 100 * count / denominator if denominator else None})
    return masks, rows, int(interior.sum())


def analyse_pixels(image, roi=None, background=None):
    background = background if background is not None else remove_background(image, roi)
    rgb, mask, quality = background["rgb"], background["mask_array"], background["quality"]
    measuring_mask = mask if quality["valid_estimate"] else np.zeros_like(mask)
    masks, rows, measured_pixels = colour_regions(rgb, measuring_mask)
    denominator = int(measuring_mask.sum())
    tinted = rgb.astype(np.float32)
    for name, region in masks.items():
        selected = region.astype(bool)
        tinted[selected] = .4 * tinted[selected] + .6 * np.asarray(COLOURS[name])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = np.clip(tinted, 0, 255).astype(np.uint8)
    if quality["valid_estimate"]:
        cv2.drawContours(outline, contours, -1, (108, 244, 154), 1)
    foreground_view = rgb.copy()
    foreground_view[mask == 0] = (19, 43, 52)
    overlay = Image.fromarray(outline).resize(image.size, Image.Resampling.NEAREST)
    return {"quality": quality, "measurements": rows, "foreground_pixels": denominator,
            "grid_pixels": SIZE * SIZE, "mask": Image.fromarray(mask * 255),
            "foreground_image": Image.fromarray(foreground_view), "overlay": overlay,
            "cutout": background["cutout"], "background_removed_before_measurement": True,
            "interior_pixels_measured": measured_pixels, "measurement_policy": "foreground_hsv_v2",
            "interpretation": "Descriptive colour regions on estimated foreground, not a disease segmentation or disease probability.",
            "iou": None, "dice": None}


@lru_cache(maxsize=256)
def _cached_mask(raw_rgb):
    image = Image.frombytes("RGB", (SIZE, SIZE), raw_rgb)
    return foreground(image)[1]


def mask_for_image(image):
    image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return _cached_mask(image.tobytes()).copy()


class PixelTransform:
    def __init__(self, train=False):
        self.train = train
        self.spatial = transforms.Compose([transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=8, translate=(.025, .025), scale=(.97, 1.03))])
        self.colour = transforms.ColorJitter(brightness=.08, contrast=.08, saturation=.04)

    def __call__(self, image):
        if image.mode != "RGBA":
            rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            rgba = rgb.copy()
            rgba.putalpha(Image.fromarray(mask_for_image(rgb) * 255))
        else:
            rgba = image
        if self.train:
            rgba = self.spatial(rgba)
        rgb, alpha = rgba.convert("RGB"), rgba.getchannel("A")
        if self.train:
            rgb = self.colour(rgb)
        tensor = transforms.functional.to_tensor(rgb)
        tensor = transforms.functional.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
        mask = transforms.functional.to_tensor(alpha)
        return torch.cat([tensor, mask], dim=0)


@lru_cache(maxsize=6000)
def load_cached_rgba(path):
    path = Path(path)
    root = Path(__file__).resolve().parents[1]
    parts = path.parts[-4:]
    if parts[0] == "D2_ra_soat_2026-12-01":
        parts = ("whiteleg_external", *parts[1:])
    cached = root / "data/pixel_regions_v1" / Path(*parts).with_suffix(".png")
    with Image.open(path) as source:
        image = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    if not cached.is_file():
        raise FileNotFoundError("Thiếu mask tiền cảnh đã chuẩn bị: " + str(cached))
    with Image.open(cached) as alpha:
        if alpha.size != image.size:
            raise ValueError("Mask và RGB không khớp kích thước")
        image.putalpha(alpha.convert("L"))
    return image
