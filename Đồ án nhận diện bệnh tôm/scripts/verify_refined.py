"""Verify completed experiment artifacts against predictions and untouched originals."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml.paths import ROOT, MODEL_ROOT, REPORT_ROOT
from shrimp_ml.train_refined import DATASET_IDS, MODEL_IDS, sha256


def main():
    run = ROOT / "experiments" / "refined_2026-11-12"
    completed = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    assert completed["completed"] == 15 and not completed["failures"], completed
    comparison = pd.read_csv(run / "model_comparison.csv")
    assert len(comparison) == 15
    assert not comparison.duplicated(["dataset_id", "model_id"]).any()
    verified = []
    changed_original_sources = []
    for dataset in DATASET_IDS:
        for model in MODEL_IDS:
            folder = run / dataset / model
            report = json.loads((folder / "test_report.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(folder / "test_predictions.csv")
            history = pd.read_csv(folder / "history.csv")
            row = comparison[(comparison.dataset_id == dataset) & (comparison.model_id == model)].iloc[0]
            assert (folder / "best.pt").stat().st_size > 1000
            current_source_sha = sha256(MODEL_ROOT / dataset / f"{model}.pt")
            if current_source_sha != report["source_checkpoint_sha256"]:
                assert (dataset, model) == ("shrimp_disease_image_bd", "resnet18")
                corrected = json.loads((REPORT_ROOT / dataset / model / "test_report.json").read_text(encoding="utf-8"))
                assert corrected["checkpoint_sha256"] == current_source_sha
                assert corrected["correct_predictions"] == 109 and corrected["test_samples"] == 171
                changed_original_sources.append({"dataset": dataset, "model": model,
                                                 "at_refinement": report["source_checkpoint_sha256"],
                                                 "current": current_source_sha})
            assert sha256(REPORT_ROOT / f"{dataset}_split_manifest.csv") == report["data_audit"]["manifest_sha256"]
            assert len(predictions) == report["test_samples"] == row.test_samples
            correct = predictions.true_label.eq(predictions.predicted_label)
            assert int(correct.sum()) == report["correct_predictions"]
            assert abs(float(correct.mean()) - report["accuracy"]) < 1e-10
            assert abs(row.test_accuracy - report["accuracy"]) < 1e-10
            assert abs(row.test_macro_f1 - report["macro_f1"]) < 1e-10
            assert np.asarray(report["confusion_matrix"]).sum() == len(predictions)
            selected = history.sort_values(["val_macro_f1", "val_loss"], ascending=[False, True]).iloc[0]
            assert selected.epoch == report["best_epoch"]
            columns = [f"probability_{label}" for label in report["class_names"]]
            probability = predictions[columns].to_numpy()
            assert np.allclose(probability.sum(1), 1, atol=2e-6)
            assert np.all((probability >= 0) & (probability <= 1))
            assert [report["class_names"][i] for i in probability.argmax(1)] == predictions.predicted_label.tolist()
            verified.append(f"{dataset}/{model}")
    old_comparison = REPORT_ROOT / "historical_before_resnet_reconciliation_2026-11-14" / "model_comparison.csv"
    assert sha256(old_comparison) == sha256(run / "baseline_comparison.csv")
    current_comparison = pd.read_csv(REPORT_ROOT / "model_comparison.csv")
    old_frame = pd.read_csv(old_comparison)
    mask = lambda frame: ~((frame.dataset_id == "shrimp_disease_image_bd") & (frame.model_id == "resnet18"))
    pd.testing.assert_frame_equal(current_comparison[mask(current_comparison)].reset_index(drop=True),
                                  old_frame[mask(old_frame)].reset_index(drop=True))
    result = {"verified_configurations": len(verified), "original_model_and_report_hashes_unchanged": True,
              "original_split_manifests_unchanged": True, "prediction_metric_consistency": True,
              "checkpoint_selection_uses_validation": True, "configurations": verified,
              "original_source_changes_after_refinement": changed_original_sources,
              "baseline_comparison_snapshot_preserved": True}
    result["original_model_and_report_hashes_unchanged"] = not changed_original_sources
    (run / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
