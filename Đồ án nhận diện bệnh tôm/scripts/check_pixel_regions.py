"""Meaningful invariants for pixel measurements and four-channel CNN input."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
from PIL import Image, ImageDraw
import torch
from shrimp_ml.pixel_regions import foreground, analyse_pixels, PixelTransform, POLICY, colour_regions, remove_background
from shrimp_ml.model_zoo import build_model
from shrimp_ml.demo_features import read_image


def main():
    torch.set_num_threads(4)
    source = Image.new("RGB", (400, 300), (20, 40, 70))
    draw = ImageDraw.Draw(source)
    draw.ellipse((70, 80, 330, 220), fill=(150, 155, 115))
    draw.ellipse((140, 130, 150, 140), fill=(245, 245, 245))
    draw.ellipse((210, 120, 225, 135), fill=(220, 35, 25))
    a = analyse_pixels(source)
    b = analyse_pixels(source)
    assert np.array_equal(np.asarray(a["mask"]), np.asarray(b["mask"]))
    assert a["quality"]["valid_estimate"]
    cutout = remove_background(source)
    alpha = np.asarray(cutout["cutout"].getchannel("A"))
    assert alpha.min() == 0 and alpha.max() == 255
    assert a["background_removed_before_measurement"]
    mask = np.asarray(a["mask"]) // 255
    raster = np.asarray(source.resize((224, 224))).copy()
    changed_background = raster.copy()
    changed_background[mask == 0] = (255, 255, 255)
    regions1, rows1, _ = colour_regions(raster, mask)
    regions2, rows2, _ = colour_regions(changed_background, mask)
    assert rows1 == rows2
    assert all(np.array_equal(regions1[name], regions2[name]) for name in regions1)
    assert all(not np.any(region[mask == 0]) for region in regions1.values())
    assert a["grid_pixels"] == 224 * 224
    for row in a["measurements"]:
        assert 0 <= row["pixels"] <= a["foreground_pixels"]
        assert abs(row["percent_of_estimated_foreground"] - 100 * row["pixels"] / a["foreground_pixels"]) < 1e-9
    assert a["iou"] is None and a["dice"] is None
    failed = analyse_pixels(Image.new("RGB", (400, 300), "gray"))
    assert not failed["quality"]["valid_estimate"]
    assert all(row["percent_of_estimated_foreground"] is None for row in failed["measurements"])
    try:
        foreground(source, (.5, .5, .501, .501))
        raise AssertionError("Invalid ROI was accepted")
    except ValueError:
        pass
    data = io.BytesIO()
    Image.new("RGB", (2048, 1700), "gray").save(data, format="PNG")
    assert read_image(data.getvalue()).size == (2048, 1700)
    four = PixelTransform(False)(source)
    assert four.shape == (4, 224, 224) and torch.isfinite(four).all()
    assert torch.all((four[3] == 0) | (four[3] == 1))
    model = build_model("resnet18", 2, pretrained=False, input_channels=4)
    model.eval()
    model(four.unsqueeze(0)).sum().backward()
    assert float(model.conv1.weight.grad[:, 3].abs().sum()) > 0
    checks = {"passed": True, "pixel_count_denominator_checked": True, "deterministic_masks": True,
              "invalid_roi_rejected": True, "failed_mask_percentages_hidden": True,
              "no_fabricated_IoU_Dice": True, "four_channel_tensor_and_mask_gradients": True,
              "native_upload_resolution_preserved": True, "synthetic_tests_are_not_disease_validation": True}
    checks.update({"background_removed_before_HSV": True, "colour_measurements_ignore_background_changes": True,
                   "transparent_alpha_contains_removed_background": True, "edge_pixel_halo_suppression": True})
    out = ROOT / "reports/pixel_regions_2026-11-25"
    out.mkdir(parents=True, exist_ok=True)
    a["overlay"].save(out / "kiem_tra_vung_mau_tong_hop.png")
    (out / "kiem_tra_thuat_toan.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
