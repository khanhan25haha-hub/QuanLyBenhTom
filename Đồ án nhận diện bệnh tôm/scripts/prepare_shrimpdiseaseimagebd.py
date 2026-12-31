"""Extract and normalize the public ShrimpDiseaseImageBD raw-image archive."""

from __future__ import annotations

import argparse
import csv
import re
import zipfile
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_DIRS = {
    "1. Healthy": "Healthy",
    "2. BG": "BG",
    "3. WSSV": "WSSV",
    "4. WSSV_BG": "BG_WSSV",
}


def specimen_group(class_name: str, image_path: Path) -> str:
    stem = image_path.stem
    match = re.match(r"^(.*?)-img-\d+$", stem, flags=re.IGNORECASE)
    specimen_key = match.group(1) if match else stem
    return f"{class_name}:{specimen_key}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract ShrimpDiseaseImageBD into normalized class folders and write specimen groups."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/raw/source_downloads/shrimp_disease_image_bd_raw.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/shrimp_disease_image_bd"),
    )
    args = parser.parse_args()

    archive = args.archive.resolve()
    output = args.output.resolve()
    source_dir = output / "classes"
    group_csv = output / "groups.csv"
    extracted_dir = output / "archive_contents"

    if not archive.is_file():
        raise FileNotFoundError(f"Archive not found: {archive}")
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Move it aside before preparing again."
        )

    output.mkdir(parents=True)
    extracted_dir.mkdir()
    with zipfile.ZipFile(archive) as zip_file:
        members = [
            name
            for name in zip_file.namelist()
            if name.lower().endswith(tuple(IMAGE_SUFFIXES))
            and not name.startswith("__MACOSX/")
        ]
        zip_file.extractall(extracted_dir, members=members)

    raw_root = extracted_dir / "Raw Images"
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Expected class root not found: {raw_root}")

    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for archive_class, class_name in CLASS_DIRS.items():
        class_source = raw_root / archive_class
        if not class_source.is_dir():
            raise FileNotFoundError(f"Expected class directory not found: {class_source}")
        class_target = source_dir / class_name
        class_target.parent.mkdir(parents=True, exist_ok=True)
        class_source.rename(class_target)

        image_paths = sorted(
            path
            for path in class_target.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        counts[class_name] = len(image_paths)
        for image_path in image_paths:
            rows.append(
                {
                    "relative_path": image_path.relative_to(source_dir).as_posix(),
                    "group_id": specimen_group(class_name, image_path),
                }
            )

    with group_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "group_id"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Prepared {len(rows)} images in {source_dir}")
    for class_name, count in counts.items():
        print(f"  {class_name}: {count}")
    print(f"Specimen-group manifest: {group_csv}")


if __name__ == "__main__":
    main()
