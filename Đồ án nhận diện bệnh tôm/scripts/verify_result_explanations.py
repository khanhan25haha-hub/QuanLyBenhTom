"""Audit one held-out image per dataset against its saved prediction report."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image

from shrimp_ml.inference import explain_loaded, load_checkpoint
from shrimp_ml.paths import ROOT


CASES = {
    "shrimp_disease_image_bd": "densenet121",
    "tiger_shrimp_bd": "efficientnet_b0",
    "shrimp_web_curated": "efficientnet_b0",
}
REVISION = ROOT / "experiments" / "refined_2026-11-12"


def main():
    torch.set_num_threads(2)
    audited = []
    for dataset_id, model_id in CASES.items():
        directory = REVISION / dataset_id / model_id
        with (directory / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            predictions = list(csv.DictReader(handle))
        recorded = predictions[0]
        with (directory / "test_report.json").open(encoding="utf-8") as handle:
            report = json.load(handle)
        image_path = Path(recorded["path"])
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        predictor = load_checkpoint(directory / "best.pt", torch.device("cpu"))
        result = explain_loaded(image, predictor, torch.device("cpu"))
        assert result["dataset_id"] == dataset_id
        assert result["prediction"] == result["probabilities"][0][0]
        assert result["prediction"] == recorded["predicted_label"]
        assert abs(result["confidence"] - result["probabilities"][0][1]) < 1e-8
        assert abs(sum(score for _, score in result["probabilities"]) - 1) < 1e-5
        assert result["overlay"] is not None
        assert result["overlay"].size == image.size
        verified_correct = sum(row["predicted_label"] == row["true_label"] for row in predictions)
        assert len(predictions) == report["test_samples"]
        assert verified_correct == report["correct_predictions"]
        assert abs(report["accuracy"] - verified_correct / len(predictions)) < 1e-12
        audited.append({
            "dataset": dataset_id, "model": model_id,
            "test_image": str(image_path), "actual_label": recorded["true_label"],
            "predicted_label": result["prediction"],
            "matches_test_label": result["prediction"] == recorded["true_label"],
            "model_score": round(result["confidence"], 6),
            "test_accuracy": report["accuracy"],
            "verified_test_correct": verified_correct,
            "verified_test_samples": len(predictions),
            "heatmap_focus": result["heatmap_focus"],
            "heatmap_method": result["heatmap_method"],
        })
        del predictor
    destination = REVISION / "demo_result_audit.json"
    destination.write_text(json.dumps(audited, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audited, ensure_ascii=False, indent=2))
    print(f"PASS: saved audit to {destination}")


if __name__ == "__main__":
    main()
