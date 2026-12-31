"""D3: frozen DINOv2, deterministic train-only augmentation and grouped CV.

The existing validation and test sets stay unchanged. Images produced by
augmentation are never counted as additional source photographs.
"""
import csv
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
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from scripts.train_dinov2_probe import ImagePaths, features, evaluate, TRANSFORM

DATASET = "shrimp_web_curated"
RUN = ROOT / "experiments/d3_tang_cuong_2026-11-25"
OUTPUT = RUN / DATASET
SEED = 20261125


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class TrainingViews(Dataset):
    def __init__(self, dataset):
        self.samples = dataset.samples

    def __len__(self):
        return len(self.samples) * 4

    def __getitem__(self, index):
        path, label = self.samples[index // 4]
        with Image.open(path) as source:
            image = source.convert("RGB")
        view = index % 4
        if view == 1:
            image = ImageOps.mirror(image)
        elif view == 2:
            image = ImageEnhance.Brightness(image).enhance(.90)
        elif view == 3:
            image = ImageEnhance.Brightness(image).enhance(1.10)
        return TRANSFORM(image), label, str(path.relative_to(ROOT))


def group_weights(y, groups):
    sizes = Counter(zip(y, groups))
    class_groups = Counter(label for label, group in sizes)
    weights = np.asarray([1 / (sizes[(label, group)] * class_groups[label])
                          for label, group in zip(y, groups)])
    return weights / weights.mean()


def main():
    if (RUN / "completion.json").exists():
        raise SystemExit("Experiment already complete; refusing to overwrite its evidence.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    manifest_path = ROOT / "reports" / f"{DATASET}_split_manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    manifest = manifest[manifest.status.eq("included")]
    assert manifest.groupby("group_id").split.nunique().max() == 1
    assert manifest.groupby("sha256").split.nunique().max() == 1
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    plan = {"dataset_id": DATASET, "seed": SEED, "manifest_sha256": manifest_sha,
            "new_source_images": 0, "original_train_images": 551, "train_views_per_image": 4,
            "augmentations": ["original", "horizontal mirror", "brightness 0.90", "brightness 1.10"],
            "selection": "5-fold StratifiedGroupKFold on TRAIN groups only; highest out-of-fold macro-F1, then lower OOF log-loss, then stable grid order",
            "grid": {"C": [.01, .1, 1., 10.], "group_weights": [False, True]},
            "validation_policy": "Original 121 images, single evaluation after train-CV selection",
            "test_policy": "Original 117 images, evaluated after training; reused research benchmark, not external confirmation",
            "labels": "Source symptom annotations, not laboratory-confirmed WSSV"}
    write(RUN / "plan.json", plan)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = ROOT / "work/torch_cache/hub"
    backbone = torch.hub.load(str(cache / "facebookresearch_dinov2_main"), "dinov2_vits14", source="local", pretrained=False)
    backbone.load_state_dict(torch.load(cache / "checkpoints/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True))
    backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    folder = ROOT / "data/processed" / DATASET
    classes = sorted(p.name for p in (folder / "train").iterdir() if p.is_dir())
    arrays = {}
    for split in ["train", "val", "test"]:
        ds = ImagePaths(folder / split, classes)
        if split == "train":
            ds = TrainingViews(ds)
        print(f"Extracting {split}: {len(ds)} views", flush=True)
        arrays[split] = features(backbone, ds, device)
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    x, y, paths = arrays["train"]
    lookup = {tuple(PureWindowsPath(row.output_path).parts[-3:]): row.group_id for row in manifest.itertuples()}
    groups = np.asarray([lookup[tuple(PureWindowsPath(p).parts[-3:])] for p in paths])
    # All four variants of an image, and every near-duplicate in its source
    # group, must stay together in every fold.
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, groups))
    write(RUN / "folds.json", [{"fold": i, "fit_groups": sorted(set(groups[a])), "held_out_groups": sorted(set(groups[b]))}
                               for i, (a, b) in enumerate(folds)])
    candidates, best = [], None
    for balanced in [False, True]:
        for c in [.01, .1, 1., 10.]:
            probabilities = np.zeros((len(y), len(classes)))
            for fit, held_out in folds:
                assert not set(groups[fit]) & set(groups[held_out])
                scaler = StandardScaler().fit(x[fit])
                head = LogisticRegression(C=c, max_iter=3000, random_state=SEED)
                weights = group_weights(y[fit], groups[fit]) if balanced else None
                head.fit(scaler.transform(x[fit]), y[fit], sample_weight=weights)
                probabilities[held_out] = head.predict_proba(scaler.transform(x[held_out]))
            scores = evaluate(y, probabilities, classes)
            entry = {"C": c, "group_weights": balanced, **scores}
            candidates.append(entry)
            print("CV", c, balanced, scores["macro_f1"], flush=True)
            key = (scores["macro_f1"], -scores["log_loss"])
            if best is None or key > best[0]:
                best = (key, entry)
    pd.DataFrame(candidates).to_csv(OUTPUT / "training_cv_candidates.csv", index=False, encoding="utf-8-sig")
    selected = best[1]
    scaler = StandardScaler().fit(x)
    head = LogisticRegression(C=selected["C"], max_iter=3000, random_state=SEED)
    head.fit(scaler.transform(x), y, sample_weight=group_weights(y, groups) if selected["group_weights"] else None)
    np.savez_compressed(OUTPUT / "linear_head.npz", coef=head.coef_, intercept=head.intercept_,
                        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, class_names=np.asarray(classes))
    report = {"dataset_id": DATASET, "model_id": "dinov2_linear_probe", "class_names": classes,
              "split_manifest_sha256": manifest_sha, "backbone_sha256": hashlib.sha256((cache / "checkpoints/dinov2_vits14_pretrain.pth").read_bytes()).hexdigest(),
              "backbone": "facebookresearch/dinov2:dinov2_vits14", "device": str(device), "seed": SEED,
              "train_n": 551, "train_views": len(y), "val_n": 121, "test_n": 117,
              "selected": selected, "selection": plan["selection"], "new_source_images": 0,
              "test_reused": True, "note": plan["test_policy"], "label_validation": plan["labels"]}
    for split, report_key in [("val", "validation"), ("test", "test")]:
        sx, sy, spaths = arrays[split]
        prob = head.predict_proba(scaler.transform(sx))
        report[report_key] = evaluate(sy, prob, classes)
        predicted = prob.argmax(1)
        pd.DataFrame({"path": spaths, "true_label": [classes[v] for v in sy],
                      "predicted_label": [classes[v] for v in predicted],
                      **{"probability_" + name: prob[:, i] for i, name in enumerate(classes)}}).to_csv(
                          OUTPUT / ("validation_predictions.csv" if split == "val" else "test_predictions.csv"), index=False, encoding="utf-8-sig")
    write(OUTPUT / "report.json", report)
    write(RUN / "completion.json", {"completed": 1, "expected": 1, "failures": []})
    write(RUN / "summary.json", {"validation": report["validation"], "test": report["test"], "new_source_images": 0})
    print(json.dumps(report["test"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
