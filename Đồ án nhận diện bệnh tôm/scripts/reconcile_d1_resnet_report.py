"""Re-evaluate the later D1 ResNet18 checkpoint and replace its stale baseline row."""

import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from shrimp_ml.inference import load_checkpoint
from shrimp_ml.metrics import classification_metrics
from shrimp_ml.paths import DATA_ROOT, MODEL_ROOT, REPORT_ROOT


def main():
    torch.set_num_threads(4)
    dataset_id, model_id = "shrimp_disease_image_bd", "resnet18"
    checkpoint_path = MODEL_ROOT / dataset_id / f"{model_id}.pt"
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    model, checkpoint, transform = load_checkpoint(
        checkpoint_path, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = next(model.parameters()).device
    train_ds = ImageFolder(DATA_ROOT / dataset_id / "train")
    test_ds = ImageFolder(DATA_ROOT / dataset_id / "test", transform=transform)
    assert train_ds.classes == test_ds.classes == checkpoint["class_names"]
    weights = compute_class_weight("balanced", classes=np.arange(len(train_ds.classes)), y=np.asarray(train_ds.targets))
    criterion = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=device))
    loader = DataLoader(test_ds, batch_size=checkpoint["batch_size"], shuffle=False, num_workers=0)
    true, predicted, paths = [], [], []
    loss_sum = 0.0
    start = time.perf_counter()
    with torch.inference_mode():
        offset = 0
        for images, labels in loader:
            logits = model(images.to(device))
            y = labels.to(device)
            loss_sum += float(criterion(logits, y).item()) * len(labels)
            values = logits.argmax(dim=1).cpu().tolist()
            true.extend(labels.tolist())
            predicted.extend(values)
            paths.extend(str(path) for path, _ in test_ds.samples[offset:offset + len(labels)])
            offset += len(labels)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    metrics = classification_metrics(true, predicted, train_ds.classes)
    report_dir = REPORT_ROOT / dataset_id / model_id
    current_report = report_dir / "test_report.json"
    comparison_path = REPORT_ROOT / "model_comparison.csv"
    history_dir = REPORT_ROOT / "historical_before_resnet_reconciliation_2026-11-14"
    history_dir.mkdir(parents=True, exist_ok=True)
    if not (history_dir / "d1_resnet18_test_report.json").exists():
        shutil.copy2(current_report, history_dir / "d1_resnet18_test_report.json")
        shutil.copy2(comparison_path, history_dir / "model_comparison.csv")
        shutil.copy2(report_dir / "history.csv", history_dir / "d1_resnet18_history.csv")
    report = {
        "dataset_id": dataset_id, "model_id": model_id, "class_names": train_ds.classes,
        "best_epoch": checkpoint["best_epoch"], "epochs": checkpoint["epochs"],
        "batch_size": checkpoint["batch_size"], "image_size": checkpoint["image_size"],
        "learning_rate": checkpoint["learning_rate"], "pretrained": checkpoint["pretrained"],
        "seed": checkpoint["seed"], "test_loss": loss_sum / len(true),
        "inference_seconds": elapsed, "inference_ms_per_image": elapsed * 1000 / len(true),
        "correct_predictions": sum(a == b for a, b in zip(true, predicted)),
        "test_samples": len(true), "checkpoint_sha256": checkpoint_hash,
        "note": "Later checkpoint (best epoch 2, batch 16) replaced the older checkpoint after the original report. Re-evaluated on the same held-out test; historical files preserved separately.",
        **metrics,
    }
    current_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (report_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "true_label", "predicted_label"])
        for path, y, p in zip(paths, true, predicted):
            writer.writerow([path, train_ds.classes[y], train_ds.classes[p]])
    comparison = pd.read_csv(comparison_path)
    mask = (comparison.dataset_id == dataset_id) & (comparison.model_id == model_id)
    assert int(mask.sum()) == 1
    for key, value in {
        "best_epoch": report["best_epoch"], "batch_size": report["batch_size"],
        "test_accuracy": report["accuracy"], "test_macro_precision": report["macro_precision"],
        "test_macro_recall": report["macro_recall"], "test_macro_f1": report["macro_f1"],
        "test_weighted_f1": report["weighted_f1"], "test_inference_seconds": elapsed,
        "test_ms_per_image": report["inference_ms_per_image"],
    }.items():
        comparison.loc[mask, key] = value
    comparison.to_csv(comparison_path, index=False, encoding="utf-8-sig")
    print(f"D1 ResNet18 reconciled: {report['correct_predictions']}/{len(true)} = {report['accuracy']:.4%}; checkpoint SHA-256 {checkpoint_hash}")


if __name__ == "__main__":
    main()
