import sys
from pathlib import Path

from torchvision.datasets import ImageFolder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shrimp_ml.paths import DATA_ROOT
from shrimp_ml.registry import get_datasets


def main():
    from shrimp_ml.study_protocol import get_protocol
    registry = get_protocol()['data_dirs']
    assert len(registry)==3
    for dataset_id in registry:
        folder = DATA_ROOT.parents[1] / registry[dataset_id]
        print(f"\n{dataset_id}: {folder}")
        for split in ("train", "val", "test"):
            split_path = folder / split
            if not split_path.exists():
                print(f"  {split}: CHƯA CÓ")
                raise FileNotFoundError(split_path)
            dataset = ImageFolder(split_path)
            assert len(dataset)>0
            counts = {name: 0 for name in dataset.classes}
            for _, target in dataset.samples:
                counts[dataset.classes[target]] += 1
            print(f"  {split}: {len(dataset)} ảnh | {counts}")


if __name__ == "__main__":
    main()
