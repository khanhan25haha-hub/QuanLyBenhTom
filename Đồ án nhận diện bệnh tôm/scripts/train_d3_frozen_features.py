"""Train all five D3 CNN heads on fixed ImageNet features, keeping the test split."""
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path, PureWindowsPath
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from shrimp_ml.data import build_transforms
from shrimp_ml.metrics import classification_metrics
from shrimp_ml.model_zoo import MODEL_IDS, build_model

DATASET = "shrimp_web_curated"
RUN = ROOT / "experiments/d3_dac_trung_co_dinh_2026-11-24"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def head(model, name, value):
    if name == "resnet18": model.fc = value
    elif name == "densenet121": model.classifier = value
    else: model.classifier[-1] = value


@torch.inference_mode()
def extract(model, loader, device):
    result, targets = [], []
    for images, labels in loader:
        result.append(model(images.to(device)).cpu().numpy())
        targets.extend(labels.tolist())
    return np.concatenate(result), np.asarray(targets)


def main():
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261124)
    np.random.seed(20261124)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_path = ROOT / "reports" / f"{DATASET}_split_manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    manifest = manifest[manifest.status.eq("included")]
    assert manifest.groupby("group_id").split.nunique().max() == 1
    assert manifest.groupby("sha256").split.nunique().max() == 1
    sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    write(RUN / "plan.json", {"dataset": DATASET, "models": list(MODEL_IDS), "manifest_sha256": sha,
        "selection": "validation macro-F1 then lower validation log loss; test not used for fitting or head selection",
        "method": "ImageNet encoder and hidden layers frozen; StandardScaler and logistic classifier fitted to train only; absorbed into native CNN final linear layer",
        "grid": {"C": [.001, .01, .1, 1, 10], "class_weight": [None, "balanced"], "sample_weight": ["none", "group_class_balanced"]},
        "seed": 20261124, "test_policy": "Original 117 images unchanged; previously used research test, not external validation", "new_images_added": 0})
    _, transform = build_transforms(224)
    datasets = {split: ImageFolder(ROOT / "data/processed" / DATASET / split, transform=transform) for split in ["train", "val", "test"]}
    classes = datasets["train"].classes
    assert all(ds.classes == classes for ds in datasets.values())
    lookup = {tuple(PureWindowsPath(row.output_path).parts[-3:]): row.group_id for row in manifest.itertuples()}
    groups = {split: [lookup[tuple(PureWindowsPath(path).parts[-3:])] for path, _ in ds.samples] for split, ds in datasets.items()}
    train_labels = datasets["train"].targets
    group_sizes = Counter(zip(train_labels, groups["train"]))
    class_groups = Counter(label for label, group in group_sizes)
    weights = np.asarray([1/(group_sizes[(label, group)] * class_groups[label]) for label, group in zip(train_labels, groups["train"])])
    weights /= weights.mean()
    summaries, failures = [], []
    for name in MODEL_IDS:
      try:
        output = RUN / DATASET / name
        output.mkdir(parents=True, exist_ok=True)
        if (output / "test_report.json").is_file():
            report = json.loads((output / "test_report.json").read_text(encoding="utf8"))
            summaries.append({"dataset_id": DATASET, "model_id": name, "test_accuracy": report["accuracy"], "test_macro_f1": report["macro_f1"], "test_samples": report["test_samples"], "correct_predictions": report["correct_predictions"]})
            continue
        start = time.perf_counter()
        model = build_model(name, len(classes), pretrained=True)
        head(model, name, nn.Identity())
        model.to(device).eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        arrays = {}
        for split, ds in datasets.items():
            print(name, split, len(ds), "extracting", flush=True)
            arrays[split] = extract(model, DataLoader(ds, batch_size=16, num_workers=0), device)
        scaler = StandardScaler().fit(arrays["train"][0])
        xs = {split: scaler.transform(data[0]) for split, data in arrays.items()}
        candidates, best = [], None
        for weighting in ["none", "group_class_balanced"]:
          for balanced in [None, "balanced"]:
            for c in [.001, .01, .1, 1, 10]:
                classifier = LogisticRegression(C=c, class_weight=balanced, max_iter=3000, random_state=20261124)
                classifier.fit(xs["train"], arrays["train"][1], sample_weight=weights if weighting != "none" else None)
                p = classifier.predict_proba(xs["val"])
                score = (f1_score(arrays["val"][1], p.argmax(1), average="macro", zero_division=0), -log_loss(arrays["val"][1], p, labels=list(range(len(classes)))))
                entry = {"C": c, "class_weight": balanced or "none", "sample_weight": weighting, "validation_macro_f1": score[0], "validation_nll": -score[1]}
                candidates.append(entry)
                if best is None or score > best[0]: best = (score, classifier, entry)
        pd.DataFrame(candidates).to_csv(output / "validation_candidates.csv", index=False, encoding="utf-8-sig")
        classifier = best[1]
        coefficient = classifier.coef_ / scaler.scale_
        intercept = classifier.intercept_ - coefficient @ scaler.mean_
        if len(classes) == 2:
            coefficient = np.concatenate([np.zeros_like(coefficient), coefficient], axis=0)
            intercept = np.concatenate([np.zeros_like(intercept), intercept])
        layer = nn.Linear(coefficient.shape[1], len(classes)).to(device)
        with torch.no_grad():
            layer.weight.copy_(torch.as_tensor(coefficient, dtype=torch.float32, device=device))
            layer.bias.copy_(torch.as_tensor(intercept, dtype=torch.float32, device=device))
        head(model, name, layer)
        model.eval()
        # Validate the exported native CNN, not only the sklearn head.
        val_logits, val_y = extract(model, DataLoader(datasets["val"], batch_size=16), device)
        val_prob = torch.softmax(torch.from_numpy(val_logits), 1).numpy()
        assert np.max(np.abs(val_prob - classifier.predict_proba(xs["val"]))) < .002
        val_metrics = classification_metrics(val_y.tolist(), val_logits.argmax(1).tolist(), classes)
        val_nll = log_loss(val_y, val_prob, labels=[0, 1])
        checkpoint = {"dataset_id": DATASET, "model_id": name, "class_names": classes, "image_size": 224,
            "state_dict": model.cpu().state_dict(), "best_epoch": 0, "validation_macro_f1": val_metrics["macro_f1"],
            "validation_nll": float(val_nll), "temperature": 1., "experiment": RUN.name, "initialization": "ImageNet frozen features",
            "head_selection": best[2], "manifest_sha256": sha, "training_method": "frozen CNN features plus logistic head"}
        torch.save(checkpoint, output / "best.pt")
        del checkpoint
        model.to(device)
        test_start = time.perf_counter()
        logits, targets = extract(model, DataLoader(datasets["test"], batch_size=16), device)
        seconds = time.perf_counter() - test_start
        probabilities = torch.softmax(torch.from_numpy(logits), 1).numpy()
        pred = probabilities.argmax(1)
        metrics = classification_metrics(targets.tolist(), pred.tolist(), classes)
        frame = pd.DataFrame({"path": [str(p.relative_to(ROOT)) for p, _ in [(Path(p), t) for p, t in datasets["test"].samples]],
            "group_id": groups["test"], "true_label": [classes[t] for t in targets], "predicted_label": [classes[t] for t in pred], "correct": (pred == targets).tolist(),
            **{"probability_"+label: probabilities[:, i] for i, label in enumerate(classes)}})
        frame.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")
        report = {"dataset_id": DATASET, "model_id": name, "class_names": classes, "test_samples": len(targets),
            "correct_predictions": int(np.sum(pred == targets)), "validation_macro_f1": val_metrics["macro_f1"], "validation_nll": float(val_nll),
            "best_epoch": 0, "actual_epochs": 0, "training_method": "Frozen ImageNet CNN with trained logistic head; no backbone gradient updates",
            "temperature": 1., "head_selection": best[2], "test_seconds": seconds, "training_seconds": time.perf_counter()-start,
            "data_audit": {"manifest_sha256": sha}, "test_reused_from_previous_experiment": True,
            "warning": "Source symptom labels, not confirmed WSSV diagnosis; repeated research test", **metrics}
        write(output / "test_report.json", report)
        summaries.append({"dataset_id": DATASET, "model_id": name, "test_accuracy": metrics["accuracy"], "test_macro_f1": metrics["macro_f1"], "test_samples": len(targets), "correct_predictions": report["correct_predictions"]})
        pd.DataFrame(summaries).to_csv(RUN / "model_comparison.csv", index=False, encoding="utf-8-sig")
        print("DONE", name, report["correct_predictions"], "/", len(targets), f"{metrics['accuracy']:.2%}", flush=True)
        del model, arrays, layer, classifier
        gc.collect()
        if device.type == "cuda": torch.cuda.empty_cache()
      except Exception as error:
        import traceback
        failures.append({"model": name, "error": traceback.format_exc()})
        print(failures[-1]["error"], flush=True)
    write(RUN / "completion.json", {"completed": len(summaries), "expected": 5, "failures": failures})
    if failures: raise SystemExit(1)


if __name__ == "__main__": main()
