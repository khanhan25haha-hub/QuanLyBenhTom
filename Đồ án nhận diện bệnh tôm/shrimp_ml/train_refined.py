"""Reproducible, separate fine-tuning experiment; original models remain intact."""
import argparse
from . import runtime as _runtime
import gc
import hashlib
import json
import logging
import platform
import shutil
import time
import traceback
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from .data import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from .metrics import classification_metrics
from .model_zoo import MODEL_IDS, build_model
from .paths import DATA_ROOT, MODEL_ROOT, REPORT_ROOT, ROOT
from .train import set_seed

DATASET_IDS = ("shrimp_disease_image_bd", "tiger_shrimp_bd", "shrimp_web_curated", "whiteleg_external")
LOG = logging.getLogger("refined")


@lru_cache(maxsize=6000)
def cached_image(path):
    # Cache only deterministic RGB/resize, never random training augmentation.
    # This is byte-identical to the first Resize in the existing pipeline.
    with Image.open(path) as image:
        return transforms.functional.resize(image.convert("RGB"), [224, 224])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_key(value):
    # Older manifests retain the original C: root. Match the stable split/class/file.
    return tuple(PureWindowsPath(str(value)).parts[-3:])


def load_data(dataset_id, batch_size, seed, workers=0, input_policy="rgb"):
    from .study_protocol import training_paths
    data_dir, manifest_path = training_paths(dataset_id)
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    rows = manifest[manifest["split"].isin(["train", "val", "test"])]
    rows = rows[rows["status"].eq("included")]
    if rows.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError(f"Group leakage in {dataset_id}")
    if rows.groupby("sha256")["split"].nunique().max() != 1:
        raise ValueError(f"Exact duplicate leakage in {dataset_id}")
    lookup = {path_key(r.output_path): r for r in rows.itertuples()}
    if len(lookup) != len(rows):
        raise ValueError("Manifest path keys are not unique")
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=12, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    _, eval_transform = build_transforms(224)
    image_loader = cached_image
    if input_policy == "rgb_foreground_mask_v1":
        from .pixel_regions import PixelTransform, load_cached_rgba
        train_transform, eval_transform = PixelTransform(True), PixelTransform(False)
        image_loader = load_cached_rgba
    image_sets, groups, weights, loaders = {}, {}, {}, {}
    for split in ("train", "val", "test"):
        image_sets[split] = datasets.ImageFolder(
            data_dir / split,
            transform=train_transform if split == "train" else eval_transform,
            loader=image_loader,
        )
        current = image_sets[split]
        if current.classes != image_sets["train"].classes:
            raise ValueError("Class order mismatch")
        groups[split] = []
        for path, target in current.samples:
            row = lookup[path_key(path)]
            if row.class_name != current.classes[target]:
                raise ValueError("Manifest label mismatch")
            groups[split].append(row.group_id)
        if len(current) != int((rows["split"] == split).sum()):
            raise ValueError("Manifest and disk counts differ")
        group_sizes = Counter(zip(current.targets, groups[split]))
        class_group_counts = Counter(label for label, _ in group_sizes)
        weights[split] = np.array([
            1.0 / (group_sizes[(label, group)] * class_group_counts[label])
            for label, group in zip(current.targets, groups[split])
        ])
        sampler = None
        if split == "train":
            sampler = WeightedRandomSampler(
                torch.as_tensor(weights[split], dtype=torch.double),
                num_samples=len(current), replacement=True,
                generator=torch.Generator().manual_seed(seed),
            )
        loaders[split] = DataLoader(
            current, batch_size=batch_size, sampler=sampler, shuffle=False,
            num_workers=workers, persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )
    audit = {
        "manifest_sha256": sha256(manifest_path),
        "group_and_exact_overlap_between_splits": 0,
        "splits": {
            split: {"images": len(ds), "groups": len(set(groups[split])),
                    "classes": dict(Counter(ds.classes[t] for t in ds.targets))}
            for split, ds in image_sets.items()
        },
    }
    return loaders, image_sets, groups, weights, audit


def evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, targets in loader:
            output = model(images.to(device, non_blocking=True))
            logits.append(output.float().cpu())
            labels.append(targets)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(logits), torch.cat(labels), time.perf_counter() - start


def head_parameters(model, model_id):
    head = model.fc if model_id == "resnet18" else model.classifier
    if isinstance(head, nn.Sequential):
        head = head[-1]
    return set(id(p) for p in head.parameters())


def calibration(logits, targets, temperature):
    probabilities = (logits / temperature).softmax(1)
    confidence, pred = probabilities.max(1)
    correct = pred.eq(targets).float()
    ece = 0.0
    for lower in np.linspace(0, 0.9, 10):
        mask = (confidence > lower) & (confidence <= lower + 0.1)
        if mask.any():
            ece += float(mask.float().mean() * (confidence[mask].mean() - correct[mask].mean()).abs())
    return {"nll": float(nn.functional.cross_entropy(logits / temperature, targets)),
            "ece_10_bins": ece, "mean_confidence": float(confidence.mean())}


def group_bootstrap_accuracy(y_true, y_pred, groups, seed):
    frame = pd.DataFrame({"group": groups, "correct": np.asarray(y_true) == np.asarray(y_pred)})
    totals = frame.groupby("group")["correct"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, len(totals), size=(2000, len(totals)))
    samples = totals[chosen].sum(axis=1)
    return np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]).tolist()


def train_one(dataset_id, model_id, args, run_dir):
    set_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, image_sets, groups, weights, audit = load_data(
        dataset_id, args.batch_size, args.seed, args.workers, getattr(args, "input_policy", "rgb"),
    )
    classes = image_sets["train"].classes
    focus = getattr(args, "sensitivity_focus", 0.0)
    crop_min = getattr(args, "context_crop_min", 1.0)
    if crop_min < 1.0:
        if getattr(args, "input_policy", "rgb") != "rgb_foreground_mask_v1":
            raise ValueError("Aligned context crop requires the RGBA input policy")
        image_sets["train"].transform.spatial = transforms.Compose([
            transforms.RandomResizedCrop((224, 224), scale=(crop_min, 1.0), ratio=(.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=8, translate=(.025, .025), scale=(.97, 1.03)),
        ])
    input_policy = getattr(args, "input_policy", "rgb")
    channels = 4 if input_policy == "rgb_foreground_mask_v1" else 3
    out = run_dir / dataset_id / model_id
    out.mkdir(parents=True, exist_ok=True)
    fresh = dataset_id in getattr(args, "fresh_datasets", [])
    source_run = getattr(args, "source_run_id", None)
    original = (ROOT / "experiments" / source_run / dataset_id / model_id / "best.pt"
                if source_run else MODEL_ROOT / dataset_id / f"{model_id}.pt")
    if fresh:
        model = build_model(model_id, len(classes), pretrained=True, input_channels=channels)
    else:
        source = torch.load(original, map_location="cpu", weights_only=False)
        if source["class_names"] != classes or source["image_size"] != 224:
            raise ValueError("Source checkpoint class order/image size does not match")
        model = build_model(model_id, len(classes), pretrained=False, input_channels=channels)
        if channels == 4:
            expected = model.state_dict()
            for key, value in list(source["state_dict"].items()):
                if value.ndim == 4 and value.shape[1] == 3 and expected[key].shape[1] == 4:
                    expanded = torch.zeros_like(expected[key])
                    expanded[:, :3].copy_(value)
                    source["state_dict"][key] = expanded
        model.load_state_dict(source["state_dict"])
        del source
    model.to(device)
    head_ids = head_parameters(model, model_id)
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head = [p for p in model.parameters() if id(p) in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": args.backbone_lr if not fresh else 1e-4},
        {"params": head, "lr": args.head_lr if not fresh else 1e-3},
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if focus:
        from .sensitivity import SensitivityLoss
        criterion = SensitivityLoss(classes, focus)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    history = []
    best_score, best_epoch, stale = (-1.0, -float("inf")), 0, 0
    checkpoint_path = out / "best.pt"
    source_hash = sha256(original) if not fresh else None
    training_start = time.perf_counter()

    # Epoch zero is retained if fine-tuning never improves validation performance.
    for epoch in range(args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, seen = None, 0
        if epoch:
            model.train()
            # Small batches destabilize batch-normalization statistics.
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
            for parameter in backbone:
                parameter.requires_grad_(epoch > 1)
            total_loss = 0.0
            for images, targets in loaders["train"]:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    output = model(images)
                    loss = criterion(output, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach()) * len(targets)
                seen += len(targets)
            train_loss = total_loss / seen
        val_logits, val_targets, _ = evaluate(model, loaders["val"], device)
        val_metrics = classification_metrics(val_targets.tolist(), val_logits.argmax(1).tolist(), classes)
        if epoch == 0:
            baseline_validation = val_metrics
        val_nll = float(nn.functional.cross_entropy(val_logits, val_targets))
        score = (val_metrics["macro_f1"], -val_nll)
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            checkpoint = {
                "dataset_id": dataset_id, "model_id": model_id, "class_names": classes,
                "image_size": 224, "state_dict": model.state_dict(), "best_epoch": epoch,
                "validation_macro_f1": best_score[0], "validation_nll": val_nll,
                "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
                "pretrained": True, "learning_rate": args.backbone_lr,
                "experiment": args.run_id, "source_checkpoint": str(original) if not fresh else "ImageNet pretrained weights with new random classification head",
                "source_sha256": source_hash, "temperature": 1.0,
                "selection": "validation macro-F1; ties resolved by lower validation NLL",
                "input_policy": input_policy, "input_channels": channels,
                "sensitivity_focus": focus, "context_crop_min": crop_min,
            }
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            del checkpoint
        else:
            stale += 1
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_nll,
            "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_metrics["macro_f1"],
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"], "selected": improved,
            "seconds": time.perf_counter() - epoch_start,
        })
        pd.DataFrame(history).to_csv(out / "history.csv", index=False, encoding="utf-8-sig")
        write_json(run_dir / "progress.json", {
            "dataset": dataset_id, "model": model_id, "epoch": epoch,
            "max_epochs": args.epochs, "best_epoch": best_epoch,
            "val_macro_f1": val_metrics["macro_f1"], "updated_at": datetime.now().isoformat(),
        })
        LOG.info("%s | %s | epoch %s/%s | val F1=%.4f | best=%s | %.1fs",
                 dataset_id, model_id, epoch, args.epochs, val_metrics["macro_f1"],
                 best_epoch, time.perf_counter() - epoch_start)
        if epoch:
            scheduler.step()
        if epoch >= args.min_epochs and stale >= args.patience:
            break

    # All checkpoint selection is complete before test inference.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    val_logits, val_targets, _ = evaluate(model, loaders["val"], device)
    final_validation = classification_metrics(val_targets.tolist(), val_logits.argmax(1).tolist(), classes)
    temperatures = np.linspace(1.0, 5.0, 81)
    temperature = float(min(temperatures, key=lambda t: float(
        nn.functional.cross_entropy(val_logits / float(t), val_targets))))
    checkpoint["temperature"] = temperature
    checkpoint["actual_epochs"] = epoch
    if channels == 4:
        first_conv = next(module for module in model.modules() if isinstance(module, nn.Conv2d))
        checkpoint["foreground_channel_weight_norm"] = float(first_conv.weight[:, 3].detach().norm())
    torch.save(checkpoint, checkpoint_path)
    del checkpoint
    val_probability = (val_logits / temperature).softmax(1).numpy()
    pd.DataFrame({
        "path": [p for p, _ in image_sets["val"].samples], "group_id": groups["val"],
        "true_label": [classes[t] for t in val_targets],
        "predicted_label": [classes[t] for t in val_logits.argmax(1)],
        **{f"probability_{c}": val_probability[:, i] for i, c in enumerate(classes)},
    }).to_csv(out / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    test_logits, test_targets, test_seconds = evaluate(model, loaders["test"], device)
    predictions = test_logits.argmax(1)
    metrics = classification_metrics(test_targets.tolist(), predictions.tolist(), classes)
    probabilities = (test_logits / temperature).softmax(1).numpy()
    pred_frame = pd.DataFrame({
        "path": [p for p, _ in image_sets["test"].samples], "group_id": groups["test"],
        "true_label": [classes[t] for t in test_targets],
        "predicted_label": [classes[t] for t in predictions],
        "correct": test_targets.eq(predictions).tolist(),
        **{f"probability_{c}": probabilities[:, i] for i, c in enumerate(classes)},
    })
    pred_frame.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    report = {
        "dataset_id": dataset_id, "model_id": model_id, "class_names": classes,
        "run_id": args.run_id, "best_epoch": best_epoch, "actual_epochs": epoch,
        "selected_original_checkpoint": best_epoch == 0 and not fresh,
        "validation_macro_f1": best_score[0], "validation_nll": -best_score[1],
        "validation_metrics": final_validation, "baseline_validation_metrics": baseline_validation,
        "sensitivity_focus": focus, "context_crop_min": crop_min,
        "temperature": temperature, "test_samples": len(test_targets),
        "correct_predictions": int(test_targets.eq(predictions).sum()),
        "test_seconds": test_seconds, "training_seconds": time.perf_counter() - training_start,
        "group_bootstrap_accuracy_ci95": group_bootstrap_accuracy(
            test_targets.numpy(), predictions.numpy(), groups["test"], args.seed),
        "group_balanced_macro_f1": float(f1_score(test_targets, predictions,
            sample_weight=weights["test"], average="macro", zero_division=0)),
        "calibration_before": calibration(test_logits, test_targets, 1.0),
        "calibration_after": calibration(test_logits, test_targets, temperature),
        "data_audit": audit, "source_checkpoint_sha256": source_hash,
        "test_reused_from_previous_experiment": not fresh,
        "initialization": "ImageNet pretrained weights" if fresh else str(original),
        "warning": "Internal research test, not new external/clinical/species-specific validation.",
        "input_policy": input_policy, "input_channels": channels,
        "foreground_channel_weight_norm": float(first_conv.weight[:, 3].detach().norm()) if channels == 4 else None,
        "segmentation_supervision": "No lesion masks; GrabCut foreground is an unsupervised estimate, not a disease mask" if channels == 4 else None,
        **metrics,
    }
    write_json(out / "test_report.json", report)
    LOG.info("DONE %s/%s: accuracy=%.2f%% macro-F1=%.2f%% selected_epoch=%s",
             dataset_id, model_id, metrics["accuracy"] * 100, metrics["macro_f1"] * 100, best_epoch)
    del model, optimizer, scaler, loaders, image_sets
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="refined_2026-11-12")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_IDS, default=list(DATASET_IDS))
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=list(MODEL_IDS))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--input-policy", choices=["rgb", "rgb_foreground_mask_v1"], default="rgb")
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--source-run-id", default=None)
    parser.add_argument("--fresh-datasets", nargs="*", choices=DATASET_IDS, default=[])
    parser.add_argument("--sensitivity-focus", type=float, default=0.0)
    parser.add_argument("--context-crop-min", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 <= args.sensitivity_focus <= 1 or not .5 <= args.context_crop_min <= 1:
        parser.error("sensitivity-focus must be 0..1 and context-crop-min .5..1")
    if not args.run_id or Path(args.run_id).name != args.run_id:
        parser.error("run-id must be a single directory name")
    if args.source_run_id and Path(args.source_run_id).name != args.source_run_id:
        parser.error("source-run-id must be a single directory name")
    run_dir = ROOT / "experiments" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(run_dir / "training.log", encoding="utf-8"),
    ])
    if args.audit_only:
        for dataset_id in args.datasets:
            _, _, _, _, audit = load_data(dataset_id, args.batch_size, args.seed)
            write_json(run_dir / dataset_id / "preflight.json", audit)
            LOG.info("AUDIT OK %s %s", dataset_id, audit)
        return
    plan = {**vars(args), "python": platform.python_version(), "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "created_at": datetime.now().isoformat(),
            "method": "Warm start existing checkpoints; group/class balanced train sampling; "
                      "1 epoch head warmup; frozen BN; differential LR; cosine schedule; "
                      "AMP; gradient clipping; label smoothing; validation-only checkpoint selection; "
                      "validation-only temperature softening; fixed original splits.",
            "new_internet_images_added": 0,
            "fresh_dataset_learning_rates": {"backbone": 1e-4, "head": 1e-3},
            "external_dataset_policy": "Whiteleg source labels only, ambiguous/multilabel and known cross-dataset duplicates excluded; no clinical validation claim",
            "test_policy": "Same research test as earlier run; no claim of external validation."}
    if args.sensitivity_focus:
        plan["method"] += " Auxiliary binary CE with 1.5 positive cost to penalize missed source-positive labels; original negative labels retained."
    if args.context_crop_min < 1:
        plan["method"] += f" Train-only aligned RGBA context crop scale {args.context_crop_min}..1; fixed evaluation transforms."
    if args.input_policy == "rgb_foreground_mask_v1":
        mask_audit = ROOT / "reports/pixel_regions_2026-11-25/summary.json"
        if not mask_audit.is_file():
            raise ValueError("Prepare and audit foreground masks before starting training")
        plan["pixel_region_audit"] = json.loads(mask_audit.read_text(encoding="utf-8"))
        plan["method"] += " RGB plus deterministic estimated foreground as a fourth input channel; aligned train-only spatial augmentation; no lesion mask supervision."
        plan["mask_audit_sha256"] = sha256(mask_audit)
    plan_path = run_dir / "plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text(encoding="utf-8"))
        for key, value in vars(args).items():
            # Plans recorded before sensitivity fine-tuning used these defaults.
            previous_value = previous.get(key, {"sensitivity_focus": 0.0, "context_crop_min": 1.0}.get(key))
            if previous_value != value:
                raise ValueError(f"Cannot change registered plan when resuming: {key}")
    else:
        write_json(plan_path, plan)
        shutil.copy2(REPORT_ROOT / "model_comparison.csv", run_dir / "baseline_comparison.csv")
        shutil.copy2(Path(__file__), run_dir / "training_code_snapshot.py")
    rows, failures = [], []
    for dataset_id in args.datasets:
        for model_id in args.models:
            report_path = run_dir / dataset_id / model_id / "test_report.json"
            try:
                if report_path.exists():
                    result = json.loads(report_path.read_text(encoding="utf-8"))
                    LOG.info("RESUME skip completed %s/%s", dataset_id, model_id)
                else:
                    result = train_one(dataset_id, model_id, args, run_dir)
                rows.append({
                    "dataset_id": dataset_id, "model_id": model_id,
                    "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"],
                    "best_epoch": result["best_epoch"], "actual_epochs": result["actual_epochs"],
                    "test_samples": result["test_samples"], "correct_predictions": result["correct_predictions"],
                    "temperature": result["temperature"], "training_seconds": result["training_seconds"],
                })
                pd.DataFrame(rows).to_csv(run_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
            except Exception:
                failures.append({"dataset": dataset_id, "model": model_id, "error": traceback.format_exc()})
                LOG.exception("FAILED %s/%s", dataset_id, model_id)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    write_json(run_dir / "completion.json", {
        "completed": len(rows), "expected": len(args.datasets) * len(args.models),
        "failures": failures, "finished_at": datetime.now().isoformat(),
    })
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
