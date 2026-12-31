import argparse

from .model_zoo import MODEL_IDS
from .paths import DATA_ROOT, ensure_output_dirs
from .registry import get_datasets
from .train import train_one


def main():
    parser = argparse.ArgumentParser(description="Train five architectures separately on each ready dataset.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--datasets", nargs="*", help="Optional list of dataset IDs")
    parser.add_argument(
        "--models",
        nargs="*",
        choices=MODEL_IDS,
        help="Optional subset of model IDs, useful for resuming an interrupted comparison.",
    )
    args = parser.parse_args()

    ensure_output_dirs()
    registry = get_datasets()
    selected = args.datasets or list(registry)
    selected_models = args.models or list(MODEL_IDS)
    missing = [
        dataset_id for dataset_id in selected
        if not all((DATA_ROOT / dataset_id / split).is_dir() for split in ("train", "val", "test"))
    ]
    if missing:
        paths = "\n".join(f"- {DATA_ROOT / dataset_id}" for dataset_id in missing)
        raise FileNotFoundError(
            "Thiếu train/val/test cho các bộ dữ liệu sau; hãy tạo chúng bằng scripts/split_dataset.py:\n"
            + paths
        )
    for dataset_id in selected:
        dataset_dir = DATA_ROOT / dataset_id
        for model_id in selected_models:
            print(f"\n=== {dataset_id} / {model_id} ===")
            train_one(
                dataset_id=dataset_id,
                model_id=model_id,
                epochs=args.epochs,
                batch_size=args.batch_size,
                image_size=args.image_size,
                learning_rate=args.learning_rate,
                pretrained=not args.no_pretrained,
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
