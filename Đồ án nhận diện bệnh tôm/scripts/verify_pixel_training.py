"""Audit all 20 new CNN reports, identities and real RGB+mask inference."""
import gc
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
from shrimp_ml.inference import load_checkpoint, predict_loaded, explain_loaded
from shrimp_ml.pixel_regions import POLICY, PixelTransform, load_cached_rgba, _cached_mask
from shrimp_ml.train_refined import DATASET_IDS
from shrimp_ml.model_zoo import MODEL_IDS

RUN = ROOT / "experiments/huan_luyen_diem_anh_2026-11-25"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(dataset, value):
    return ROOT / "data/processed" / dataset / Path(*PureWindowsPath(str(value)).parts[-3:])


def main():
    completion = read(RUN / "completion.json")
    assert completion["completed"] == completion["expected"] == 20 and not completion["failures"]
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = []
    for dataset in DATASET_IDS:
        manifest_path = ROOT / "reports" / f"{dataset}_split_manifest.csv"
        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        manifest = manifest[manifest.status.eq("included")]
        assert manifest.groupby("group_id").split.nunique().max() == 1
        assert manifest.groupby("sha256").split.nunique().max() == 1
        selected = manifest[manifest.split.eq("test")]
        expected = {str(resolve(dataset, r.output_path).resolve()): r.class_name for r in selected.itertuples()}
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        for model in MODEL_IDS:
            folder = RUN / dataset / model
            report = read(folder / "test_report.json")
            assert report["dataset_id"] == dataset and report["model_id"] == model
            assert report["input_policy"] == POLICY and report["input_channels"] == 4
            assert report["actual_epochs"] >= 4
            assert report["data_audit"]["manifest_sha256"] == manifest_sha
            assert report["test_reused_from_previous_experiment"]
            frame = pd.read_csv(folder / "test_predictions.csv")
            assert not frame.path.duplicated().any()
            assert len(frame) == len(expected) == report["test_samples"]
            assert {str(resolve(dataset, p).resolve()) for p in frame.path} == set(expected)
            classes = report["class_names"]
            for row in frame.itertuples():
                assert row.true_label == expected[str(resolve(dataset, row.path).resolve())]
            y = [classes.index(v) for v in frame.true_label]
            yp = [classes.index(v) for v in frame.predicted_label]
            accuracy = accuracy_score(y, yp)
            macro_f1 = f1_score(y, yp, average="macro", labels=range(len(classes)), zero_division=0)
            assert abs(accuracy - report["accuracy"]) < 1e-12
            assert abs(macro_f1 - report["macro_f1"]) < 1e-12
            assert confusion_matrix(y, yp, labels=range(len(classes))).tolist() == report["confusion_matrix"]
            probabilities = frame[["probability_" + name for name in classes]].to_numpy()
            assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
            assert np.allclose(probabilities.sum(1), 1, atol=1e-5)
            assert np.array_equal(probabilities.argmax(1), yp)
            predictor = load_checkpoint(folder / "best.pt", device)
            assert predictor[1]["class_names"] == classes and predictor[1]["input_channels"] == 4
            single_tests = []
            for index, name in enumerate(classes):
                row = frame[frame.true_label.eq(name)].iloc[0]
                path = resolve(dataset, row.path)
                with Image.open(path) as source:
                    image = source.convert("RGB")
                # Same algorithm, same original pixels, cache versus live path.
                cached = PixelTransform(False)(load_cached_rgba(path))
                actual = predictor[2](image)
                assert torch.equal(cached, actual), (dataset, model, "mask/preprocessing mismatch")
                _cached_mask.cache_clear()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                result = explain_loaded(image, predictor, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                delta = max(abs(value - row["probability_" + label]) for label, value in result["probabilities"])
                assert delta < .005, (dataset, model, name, delta)
                assert result["prediction"] == row.predicted_label, (dataset, model, name, result["prediction"], row.predicted_label)
                assert abs(sum(v for _, v in result["probabilities"]) - 1) < 1e-5
                single_tests.append({"true_label": name, "predicted_label": result["prediction"],
                                     "single_inference_matches": True, "maximum_probability_difference": float(delta),
                                     "heatmap_available": result["overlay"] is not None,
                                     "seconds_with_uncached_foreground_and_explanation": seconds})
                if index == 0 and model == "mobilenet_v3_small" and result["overlay"] is not None:
                    result["overlay"].save(RUN / (dataset + "_gradcam.png"))
            first_conv = next(module for module in predictor[0].modules() if isinstance(module, torch.nn.Conv2d))
            norm = float(first_conv.weight[:, 3].detach().norm())
            assert abs(norm - report["foreground_channel_weight_norm"]) < 1e-6
            all_results.append({"dataset_id": dataset, "model_id": model, "test_samples": len(frame),
                                "correct": int((frame.true_label == frame.predicted_label).sum()),
                                "accuracy": float(accuracy), "macro_f1": float(macro_f1),
                                "best_epoch": report["best_epoch"], "actual_epochs": report["actual_epochs"],
                                "foreground_channel_weight_norm": norm,
                                "selected_checkpoint_uses_learned_mask_channel": norm > 0,
                                "checkpoint_sha256": hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest(),
                                "real_single_image_checks": single_tests})
            print("PASS", dataset, model, f"{accuracy:.2%}", "mask norm", norm, flush=True)
            (RUN / "tien_do_kiem_chung.json").write_text(json.dumps({"verified": len(all_results), "expected": 20}), encoding="utf-8")
            del predictor
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    evidence = {"passed": True, "verified_configurations": len(all_results), "expected": 20,
                "classification_predictions_checked": sum(row["test_samples"] for row in all_results),
                "input_policy": POLICY, "test_reused": True, "new_source_images": 0,
                "lesion_mask_ground_truth_available": False, "lesion_iou": None, "lesion_dice": None,
                "clinical_validation": False, "configurations": all_results,
                "timing_note": "One image per source class per model, after weight loading; includes fresh GrabCut and explanation, not a representative latency benchmark."}
    (RUN / "KIỂM CHỨNG 20 MÔ HÌNH.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS all 20 new RGB+mask configurations", flush=True)


if __name__ == "__main__":
    main()
