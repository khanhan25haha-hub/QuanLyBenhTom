import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

from .data import create_loaders
from .metrics import classification_metrics
from .model_zoo import MODEL_IDS, build_model
from .paths import DATA_ROOT, MODEL_ROOT, REPORT_ROOT, ensure_output_dirs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    all_true: list[int] = []
    all_pred: list[int] = []
    loss_sum = 0.0
    sample_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    if not training and device.type == "cuda":
        torch.cuda.synchronize(device)
    started_at = time.perf_counter() if not training else None
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            predictions = logits.argmax(dim=1)
            batch_size = targets.size(0)
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size
            all_true.extend(targets.detach().cpu().tolist())
            all_pred.extend(predictions.detach().cpu().tolist())

    elapsed_seconds = None
    if not training:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds = time.perf_counter() - started_at
    return loss_sum / max(sample_count, 1), all_true, all_pred, elapsed_seconds


def append_metrics(row: dict) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    output = REPORT_ROOT / "model_comparison.csv"
    frame = pd.DataFrame([row])
    if output.exists():
        previous = pd.read_csv(output)
        previous = previous[
            ~((previous["dataset_id"] == row["dataset_id"]) & (previous["model_id"] == row["model_id"]))
        ]
        frame = pd.concat([previous, frame], ignore_index=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")


def train_one(
    dataset_id: str,
    model_id: str,
    epochs: int,
    batch_size: int,
    image_size: int,
    learning_rate: float,
    pretrained: bool,
    seed: int,
) -> dict:
    if model_id not in MODEL_IDS:
        raise ValueError(f"model_id phải là một trong: {', '.join(MODEL_IDS)}")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_dir = DATA_ROOT / dataset_id
    loaders, class_names, train_dataset = create_loaders(
        dataset_dir, batch_size=batch_size, image_size=image_size
    )
    model = build_model(model_id, num_classes=len(class_names), pretrained=pretrained).to(device)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=np.asarray(train_dataset.targets),
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_epoch = 0
    checkpoint_path = MODEL_ROOT / dataset_id / f"{model_id}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        train_loss, _, _, _ = run_epoch(model, loaders["train"], criterion, optimizer, device, True)
        val_loss, val_true, val_pred, _ = run_epoch(model, loaders["val"], criterion, None, device, False)
        val_metrics = classification_metrics(val_true, val_pred, class_names)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        tqdm.write(
            f"{dataset_id} | {model_id} | epoch {epoch}/{epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "dataset_id": dataset_id,
                    "model_id": model_id,
                    "class_names": class_names,
                    "image_size": image_size,
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "validation_macro_f1": best_val_f1,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "pretrained": pretrained,
                    "seed": seed,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_true, test_pred, inference_seconds = run_epoch(
        model, loaders["test"], criterion, None, device, False
    )
    test_metrics = classification_metrics(test_true, test_pred, class_names)
    inference_ms_per_image = 1000 * inference_seconds / max(len(test_true), 1)

    report_dir = REPORT_ROOT / dataset_id / model_id
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "test_report.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset_id": dataset_id,
                "model_id": model_id,
                "class_names": class_names,
                "best_epoch": best_epoch,
                "epochs": epochs,
                "batch_size": batch_size,
                "image_size": image_size,
                "learning_rate": learning_rate,
                "pretrained": pretrained,
                "seed": seed,
                "test_loss": test_loss,
                "inference_seconds": inference_seconds,
                "inference_ms_per_image": inference_ms_per_image,
                **test_metrics,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    pd.DataFrame(history).to_csv(report_dir / "history.csv", index=False, encoding="utf-8-sig")

    row = {
        "dataset_id": dataset_id,
        "model_id": model_id,
        "classes": " | ".join(class_names),
        "best_epoch": best_epoch,
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": image_size,
        "learning_rate": learning_rate,
        "pretrained": pretrained,
        "seed": seed,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_precision": test_metrics["macro_precision"],
        "test_macro_recall": test_metrics["macro_recall"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "test_inference_seconds": inference_seconds,
        "test_ms_per_image": inference_ms_per_image,
        "test_samples": len(test_true),
        "device": str(device),
    }
    append_metrics(row)
    return row


def parse_args():
    parser = argparse.ArgumentParser(description="Train one shrimp image classifier.")
    parser.add_argument("--dataset", required=True, help="ID trong config/datasets.yaml")
    parser.add_argument("--model", required=True, choices=MODEL_IDS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_output_dirs()
    result = train_one(
        dataset_id=args.dataset,
        model_id=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.learning_rate,
        pretrained=not args.no_pretrained,
        seed=args.seed,
    )
    print(pd.Series(result).to_string())


if __name__ == "__main__":
    main()
