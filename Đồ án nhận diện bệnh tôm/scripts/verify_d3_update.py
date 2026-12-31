"""Re-run D3 test inference and audit saved results before demo release."""
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path, PureWindowsPath
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
from shrimp_ml.dino_probe import load_probe, explain_probe, TRANSFORM, _logits
from shrimp_ml.inference import load_checkpoint, predict_loaded

RUN = ROOT / "experiments/d3_tang_cuong_2026-11-25"
DATASET = "shrimp_web_curated"


def actual_path(value):
    return ROOT / "data/processed" / DATASET / Path(*PureWindowsPath(value).parts[-3:])


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = RUN / DATASET
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    manifest_path = ROOT / "reports" / f"{DATASET}_split_manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    manifest = manifest[manifest.status.eq("included")]
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == report["split_manifest_sha256"]
    assert manifest.groupby("group_id").split.nunique().max() == 1
    assert manifest.groupby("sha256").split.nunique().max() == 1
    for row in manifest.itertuples():
        path = actual_path(row.output_path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256, path
        with Image.open(path) as image:
            image.verify()
    classes = report["class_names"]
    test_manifest = manifest[manifest.split.eq("test")]
    truth = {str(actual_path(row.output_path).resolve()): row.class_name for row in test_manifest.itertuples()}
    frame = pd.read_csv(output / "test_predictions.csv")
    assert len(frame) == len(truth) == 117 and not frame.path.duplicated().any()
    assert {str(actual_path(p).resolve()) for p in frame.path} == set(truth)
    for row in frame.itertuples():
        assert row.true_label == truth[str(actual_path(row.path).resolve())]
    folds = json.loads((RUN / "folds.json").read_text(encoding="utf-8"))
    train_groups = set(manifest[manifest.split.eq("train")].group_id)
    held_counts = Counter()
    for fold in folds:
        fit, held = set(fold["fit_groups"]), set(fold["held_out_groups"])
        assert not fit & held and fit | held == train_groups
        held_counts.update(held)
    assert set(held_counts) == train_groups and set(held_counts.values()) == {1}
    cv = pd.read_csv(output / "training_cv_candidates.csv")
    chosen = cv.sort_values(["macro_f1", "log_loss"], ascending=[False, True], kind="stable").iloc[0]
    assert float(chosen.C) == report["selected"]["C"]
    assert bool(chosen.group_weights) == report["selected"]["group_weights"]
    predictor = load_probe(output / "linear_head.npz", device)
    backbone, head, loaded_classes, loaded_dataset = predictor
    assert classes == loaded_classes and loaded_dataset == DATASET
    fresh = []
    # Match the demo's single-image execution rather than the training batch.
    # GPU kernels can produce small probability differences across batch sizes.
    for start in range(0, len(frame)):
        rows = frame.iloc[start:start + 1]
        images = []
        for path in rows.path:
            with Image.open(actual_path(path)) as image:
                images.append(TRANSFORM(image.convert("RGB")))
        with torch.inference_mode():
            logits = _logits(backbone(torch.stack(images).to(device)).double(), head, len(classes))
            fresh.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(fresh)
    stored = frame[["probability_" + label for label in classes]].to_numpy()
    difference = float(np.abs(probabilities - stored).max())
    assert difference < .002, difference
    assert np.all(np.isfinite(probabilities)) and np.allclose(probabilities.sum(axis=1), 1, atol=1e-7)
    predicted = np.asarray(classes)[probabilities.argmax(1)]
    assert np.array_equal(predicted, frame.predicted_label)
    y = [classes.index(label) for label in frame.true_label]
    yp = probabilities.argmax(1)
    accuracy = accuracy_score(y, yp)
    matrix = confusion_matrix(y, yp, labels=[0, 1]).tolist()
    assert abs(accuracy - report["test"]["accuracy"]) < 1e-12
    assert matrix == report["test"]["confusion_matrix"]
    fresh_frame = pd.DataFrame({"path": frame.path, "true_label": frame.true_label, "predicted_label": predicted,
                               **{"probability_" + label: probabilities[:, i] for i, label in enumerate(classes)}})
    fresh_frame.to_csv(RUN / "kiem_thu_lai_toan_bo_117_anh.csv", index=False, encoding="utf-8-sig")
    explanations = []
    for label in classes:
        row = frame[frame.true_label.eq(label)].iloc[0]
        with Image.open(actual_path(row.path)) as image:
            explanation = explain_probe(image.convert("RGB"), predictor, device)
        assert explanation["overlay"] is not None and explanation["heatmap_method"] == "gradient_input"
        assert explanation["prediction"] == row.predicted_label
        name = "giai_thich_" + label + ".png"
        explanation["overlay"].save(RUN / name)
        explanations.append({"image": row.path, "label": label, "heatmap": name, "method": "gradient_input"})
    del predictor, backbone, head
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cnn_results = []
    frozen = ROOT / "experiments/d3_dac_trung_co_dinh_2026-11-24" / DATASET
    for folder in sorted(frozen.iterdir()):
        detail = json.loads((folder / "test_report.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(folder / "test_predictions.csv")
        assert len(predictions) == 117
        assert {str(actual_path(p).resolve()) for p in predictions.path} == set(truth)
        for row in predictions.itertuples():
            assert row.true_label == truth[str(actual_path(row.path).resolve())]
        acc = float((predictions.true_label == predictions.predicted_label).mean())
        assert abs(acc - detail["accuracy"]) < 1e-12
        predictor = load_checkpoint(folder / "best.pt", device)
        row = predictions.iloc[0]
        with Image.open(actual_path(row.path)) as image:
            result = predict_loaded(image.convert("RGB"), predictor, device)
        assert result["prediction"] == row.predicted_label
        delta = max(abs(value - row["probability_" + label]) for label, value in result["probabilities"])
        assert delta < .002
        cnn_results.append({"model": folder.name, "correct": int(round(acc * 117)), "test_accuracy": acc,
                            "real_inference_matches": True, "max_probability_difference": float(delta)})
        del predictor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print("PASS frozen CNN", folder.name, flush=True)
    evidence = {"passed": True, "actual_dino_test_images": 117, "correct": int(np.sum(np.asarray(y) == yp)),
                "accuracy": float(accuracy), "macro_f1": float(f1_score(y, yp, average="macro")),
                "inference_batch_size": 1,
                "confusion_matrix": matrix, "maximum_probability_difference": difference,
                "manifest_sha256": report["split_manifest_sha256"], "all_789_images_sha256_and_decode_verified": True,
                "groups_disjoint_across_splits": True, "grouped_cv_all_train_groups_held_out_once": True,
                "training_cv_choice_recomputed": True, "new_source_images": 0, "test_reused": True,
                "clinical_validation": False, "head_sha256": hashlib.sha256((output / "linear_head.npz").read_bytes()).hexdigest(),
                "explanations": explanations, "five_frozen_cnn_checks": cnn_results}
    (RUN / "kiem_chung_doc_lap_ma_suy_luan.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
