"""Independent DINOv2 feature-probe experiment on the three existing clean splits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
from pathlib import PureWindowsPath

import numpy as np
import sklearn
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml.paths import DATA_ROOT, REPORT_ROOT, ROOT
import pandas as pd


DATASETS = ("shrimp_disease_image_bd", "tiger_shrimp_bd", "shrimp_web_curated", "whiteleg_external")
RUN = ROOT / "experiments" / "dinov2_probe_2026-11-14"
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class ImagePaths(Dataset):
    def __init__(self, folder, class_names):
        self.samples = []
        for index, name in enumerate(class_names):
            for path in sorted((folder / name).glob("*")):
                if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    self.samples.append((path, index))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = TRANSFORM(image.convert("RGB"))
        return tensor, label, str(path.relative_to(ROOT))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def features(model, dataset, device):
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    vectors, labels, paths = [], [], []
    for batch, y, path in loader:
        output = model(batch.to(device, non_blocking=True)).float().cpu().numpy()
        vectors.append(output)
        labels.extend(y.numpy().tolist())
        paths.extend(path)
    return np.concatenate(vectors), np.asarray(labels), paths


def evaluate(y, prob, class_names):
    predicted = prob.argmax(axis=1)
    return {
        "n": int(len(y)),
        "correct": int(np.sum(predicted == y)),
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, prob, labels=np.arange(len(class_names)))),
        "confusion_matrix": confusion_matrix(y, predicted, labels=np.arange(len(class_names))).tolist(),
    }


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--run-id", default="dinov2_probe_2026-11-14")
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id:
        parser.error("run-id must be a single folder name")
    RUN = ROOT / "experiments" / args.run_id
    torch.manual_seed(20261114)
    np.random.seed(20261114)
    torch.set_num_threads(4)
    RUN.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cached_repo = ROOT / "work/torch_cache/hub/facebookresearch_dinov2_main"
    cached_weights = ROOT / "work/torch_cache/hub/checkpoints/dinov2_vits14_pretrain.pth"
    backbone = torch.hub.load(str(cached_repo), "dinov2_vits14", source="local", pretrained=False)
    backbone.load_state_dict(torch.load(cached_weights, map_location="cpu", weights_only=True))
    backbone.to(device).eval()
    backbone_hash = sha256(ROOT / "work" / "torch_cache" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth")
    summary = []
    for dataset_id in args.datasets:
        folder = DATA_ROOT / dataset_id
        output = RUN / dataset_id
        output.mkdir(parents=True, exist_ok=True)
        class_names = sorted(p.name for p in (folder / "train").iterdir() if p.is_dir())
        arrays = {}
        for split in ("train", "val", "test"):
            ds = ImagePaths(folder / split, class_names)
            print(f"{dataset_id}/{split}: extracting {len(ds)} images", flush=True)
            x, y, paths = features(backbone, ds, device)
            arrays[split] = (x, y, paths)
        x_train, y_train, _ = arrays["train"]
        x_val, y_val, _ = arrays["val"]
        x_test, y_test, test_paths = arrays["test"]
        scaler = StandardScaler().fit(x_train)
        x_train, x_val, x_test = (scaler.transform(x) for x in (x_train, x_val, x_test))
        candidates = []
        best = None
        manifest = pd.read_csv(REPORT_ROOT / f"{dataset_id}_split_manifest.csv", keep_default_na=False)
        group_lookup = {tuple(PureWindowsPath(row.output_path).parts[-3:]): row.group_id for row in manifest.itertuples() if row.status == "included" and row.split == "train"}
        train_groups = [group_lookup[tuple(PureWindowsPath(path).parts[-3:])] for path in arrays["train"][2]]
        group_sizes = Counter(zip(y_train.tolist(), train_groups))
        class_groups = Counter(label for label, group in group_sizes)
        weights = np.asarray([1 / (group_sizes[(int(label), group)] * class_groups[int(label)]) for label, group in zip(y_train, train_groups)])
        weights /= weights.mean()
        for weighting in ("none", "group_class_balanced"):
          for class_weight in (None, "balanced"):
            for c in (0.01, 0.1, 1.0, 10.0, 100.0):
                head = LogisticRegression(C=c, class_weight=class_weight, max_iter=3000, random_state=20261114)
                head.fit(x_train, y_train, sample_weight=weights if weighting == "group_class_balanced" else None)
                val = evaluate(y_val, head.predict_proba(x_val), class_names)
                entry = {"C": c, "class_weight": class_weight or "none", "sample_weight": weighting, **val}
                candidates.append(entry)
                score = (val["macro_f1"], -val["log_loss"])
                if best is None or score > best[0]:
                    best = (score, head, entry)
        head = best[1]
        np.savez_compressed(
            output / "linear_head.npz", coef=head.coef_, intercept=head.intercept_,
            scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, class_names=np.asarray(class_names),
        )
        with (output / "validation_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
            columns = ["C", "class_weight", "sample_weight", "n", "correct", "accuracy", "macro_f1", "log_loss", "confusion_matrix"]
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(candidates)
        probability = head.predict_proba(x_test)
        test = evaluate(y_test, probability, class_names)
        predicted = probability.argmax(axis=1)
        with (output / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            columns = ["path", "true_label", "predicted_label"] + ["probability_" + name for name in class_names]
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for i, path in enumerate(test_paths):
                row = {"path": path, "true_label": class_names[y_test[i]], "predicted_label": class_names[predicted[i]]}
                row.update({"probability_" + name: float(probability[i, j]) for j, name in enumerate(class_names)})
                writer.writerow(row)
        report = {
            "dataset_id": dataset_id,
            "model_id": "dinov2_linear_probe",
            "class_names": class_names,
            "backbone": "facebookresearch/dinov2:dinov2_vits14",
            "backbone_sha256": backbone_hash,
            "split_manifest_sha256": sha256(REPORT_ROOT / f"{dataset_id}_split_manifest.csv"),
            "torch_version": torch.__version__, "sklearn_version": sklearn.__version__,
            "device": str(device),
            "seed": 20261114,
            "candidate_grid": {"C": [0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": ["none", "balanced"], "sample_weight": ["none", "group_class_balanced"]},
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "source": "https://github.com/facebookresearch/dinov2",
            "preprocessing": "RGB, resize 224x224, ImageNet mean/std; frozen backbone",
            "head": "StandardScaler + LogisticRegression; fitted on training split only",
            "selection": "highest validation macro-F1; tie lowest validation log-loss",
            "selected": {"C": best[2]["C"], "class_weight": best[2]["class_weight"], "sample_weight": best[2]["sample_weight"]},
            "train_n": len(y_train), "val_n": len(y_val), "test_n": len(y_test),
            "validation": best[2], "test": test,
            "note": "Test split reused from prior experiments; not external validation. Research figures excluded.",
            "test_reused": dataset_id != "whiteleg_external",
            "label_validation": "Source labels, not independent clinical confirmation; D3/D4 carry community labels",
        }
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append({"dataset": dataset_id, "test_correct": test["correct"], "test_n": test["n"],
                        "test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"]})
        print(f"DONE {dataset_id}: {test['correct']}/{test['n']} = {test['accuracy']:.4%}, macro-F1={test['macro_f1']:.4f}", flush=True)
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RUN / "ma_nguon_huan_luyen.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
