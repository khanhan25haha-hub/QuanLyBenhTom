from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 224):
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def create_loaders(
    dataset_dir: Path,
    batch_size: int = 16,
    image_size: int = 224,
    num_workers: int = 0,
):
    train_transform, eval_transform = build_transforms(image_size)
    expected = {"train", "val", "test"}
    missing = [name for name in expected if not (dataset_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu thư mục {missing} trong {dataset_dir}. "
            "Cần có train, val, test và thư mục con theo lớp."
        )

    train_ds = datasets.ImageFolder(dataset_dir / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(dataset_dir / "val", transform=eval_transform)
    test_ds = datasets.ImageFolder(dataset_dir / "test", transform=eval_transform)

    if len(train_ds.classes) < 2:
        raise ValueError(f"Chỉ tìm thấy {len(train_ds.classes)} lớp trong {dataset_dir / 'train'}.")
    for split_name, dataset in (("val", val_ds), ("test", test_ds)):
        if dataset.classes != train_ds.classes:
            raise ValueError(
                f"Tên/thứ tự lớp ở {split_name} không khớp train. "
                f"Train={train_ds.classes}; {split_name}={dataset.classes}"
            )
        if len(dataset) == 0:
            raise ValueError(f"Tập {split_name} đang rỗng: {dataset_dir / split_name}")

    pin_memory = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        ),
    }
    return loaders, train_ds.classes, train_ds
