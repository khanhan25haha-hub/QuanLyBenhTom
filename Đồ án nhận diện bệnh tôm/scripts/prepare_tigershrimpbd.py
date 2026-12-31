"""Safely normalize a labeled TigerShrimpBD ZIP into class folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SOURCE_URL = "https://data.mendeley.com/datasets/9dj4sk5d55/1"
CLASS_ALIASES = {
    "Healthy": {"healthy", "healthyshrimp"},
    "Black Gill": {"blackgill", "blackgilldisease", "bg"},
    "Yellow Head": {"yellowhead", "yellowheaddisease", "yellowheadsyndrome", "yhd"},
    "WSSV": {"wssv", "whitespot", "whitespotsyndromevirus", "whitespotvirus"},
}
ALIAS_TO_CLASS = {
    alias: class_name
    for class_name, aliases in CLASS_ALIASES.items()
    for alias in aliases
}


def normalized_component(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    alphanumeric = re.sub(r"[^a-z0-9]", "", ascii_value.casefold())
    return re.sub(r"^\d+", "", alphanumeric)


def class_for_member(member_path: PurePosixPath) -> tuple[str, str] | None:
    matches = []
    for component in member_path.parts[:-1]:
        class_name = ALIAS_TO_CLASS.get(normalized_component(component))
        if class_name:
            matches.append((class_name, component))
    distinct_classes = {class_name for class_name, _ in matches}
    if len(distinct_classes) > 1:
        raise ValueError(
            f"Đường dẫn ZIP chứa nhiều thư mục giống nhãn lớp: {member_path.as_posix()}"
        )
    return matches[-1] if matches else None


def image_group_stem(image_name: str) -> str:
    stem = PurePosixPath(image_name).stem
    stem = re.sub(r"^aug(?:_\d+)?_", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"^resized_", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\s*-\s*copy(?:\s*\(\d+\))?$", "", stem, flags=re.IGNORECASE)
    return stem.strip().casefold()


def archive_branch(member_path: PurePosixPath) -> str | None:
    parent_names = {normalized_component(part) for part in member_path.parts[:-1]}
    if "augmented" in parent_names:
        return "Augmented"
    if "original" in parent_names:
        return "Original"
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nhập ZIP TigerShrimpBD theo nhãn thư mục, không suy đoán nhãn ảnh."
    )
    parser.add_argument(
        "--archive", type=Path,
        default=Path("data/raw/source_downloads/tiger_shrimp_bd.zip"),
    )
    parser.add_argument("--output", type=Path, default=Path("data/raw/tiger_shrimp_bd"))
    args = parser.parse_args()

    archive = args.archive.resolve()
    output = args.output.resolve()
    classes_root = output / "classes"
    if not archive.is_file():
        raise FileNotFoundError(f"Không tìm thấy ZIP: {archive}")
    if output.exists():
        raise FileExistsError(
            f"Thư mục đích đã tồn tại: {output}. Hãy kiểm tra/lưu bản cũ trước khi nhập lại."
        )

    archive_sha256 = sha256_file(archive)
    rows: list[dict[str, str]] = []
    original_rows: list[dict[str, str]] = []
    groups: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    unidentified_branch: list[str] = []
    unidentified_class: list[str] = []

    with zipfile.ZipFile(archive) as zip_file:
        image_members = [
            item for item in zip_file.infolist()
            if not item.is_dir() and PurePosixPath(item.filename).suffix.lower() in IMAGE_EXTENSIONS
            and not item.filename.startswith("__MACOSX/")
        ]
        if not image_members:
            raise ValueError("ZIP không có ảnh JPG/PNG/WEBP/BMP.")

        augmented_members = []
        original_members = []
        for item in image_members:
            member_path = PurePosixPath(item.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Đường dẫn không an toàn trong ZIP: {item.filename}")
            branch = archive_branch(member_path)
            if branch is None:
                unidentified_branch.append(item.filename)
                continue
            match = class_for_member(member_path)
            if match is None:
                unidentified_class.append(item.filename)
            elif branch == "Augmented":
                augmented_members.append((item, match))
            else:
                original_members.append((item, match))
        if unidentified_branch or unidentified_class:
            raise ValueError(
                "Không nhận diện được nhánh Original/Augmented hoặc nhãn lớp; chưa giải nén ảnh nào. "
                "Đường dẫn cần rà soát: "
                + ", ".join((unidentified_branch + unidentified_class)[:10])
            )
        if not augmented_members or not original_members:
            raise ValueError(
                "ZIP cần có cả nhánh Original và Augmented để xác định đúng bộ 3.574 ảnh công bố."
            )

        original_keys = {
            (class_name, image_group_stem(item.filename))
            for item, (class_name, _) in original_members
        }
        augmented_keys = {
            (class_name, image_group_stem(item.filename))
            for item, (class_name, _) in augmented_members
        }
        matched_original_keys = original_keys & augmented_keys

        output.mkdir(parents=True)
        for item, match in augmented_members:
            class_name, original_class_folder = match
            image_bytes = zip_file.read(item)
            digest = hashlib.sha256(image_bytes).hexdigest()
            path_digest = hashlib.sha256(item.filename.encode("utf-8")).hexdigest()[:8]
            suffix = PurePosixPath(item.filename).suffix.lower()
            filename = f"{digest[:16]}_{path_digest}{suffix}"
            target = classes_root / class_name / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(image_bytes)

            relative_path = target.relative_to(classes_root).as_posix()
            counts[class_name] += 1
            group_id = f"{class_name}:{image_group_stem(item.filename)}"
            rows.append(
                {
                    "relative_path": relative_path,
                    "class_name": class_name,
                    "class_folder_in_archive": original_class_folder,
                    "archive_path": item.filename,
                    "sha256": digest,
                    "group_id": group_id,
                    "archive_sha256": archive_sha256,
                    "source_url": SOURCE_URL,
                    "license": "CC BY 4.0",
                }
            )
            groups.append({"relative_path": relative_path, "group_id": group_id})

        for item, match in original_members:
            class_name, original_class_folder = match
            digest = hashlib.sha256(zip_file.read(item)).hexdigest()
            original_rows.append(
                {
                    "archive_path": item.filename,
                    "class_name": class_name,
                    "class_folder_in_archive": original_class_folder,
                    "sha256": digest,
                    "group_id_candidate": f"{class_name}:{image_group_stem(item.filename)}",
                    "archive_sha256": archive_sha256,
                    "use_in_model_set": "no; Augmented branch is the published 3,574-image set",
                }
            )

    if not rows:
        raise ValueError("Không nhận được ảnh nào từ ZIP.")

    manifest_path = output / "source_manifest.csv"
    originals_path = output / "original_seed_manifest.csv"
    groups_path = output / "groups.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with originals_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(original_rows[0]))
        writer.writeheader()
        writer.writerows(original_rows)
    with groups_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "group_id"])
        writer.writeheader()
        writer.writerows(groups)

    print(f"Đã nhập {len(rows)} ảnh từ nhánh Augmented vào {classes_root}")
    print(f"Đã ghi riêng {len(original_rows)} ảnh gốc làm manifest tham chiếu, không tính lần hai vào Dataset 2")
    print(f"Tên nhóm gốc khớp trực tiếp giữa hai nhánh: {len(matched_original_keys)} / {len(original_keys)}")
    for class_name in CLASS_ALIASES:
        print(f"  {class_name}: {counts[class_name]}")
    missing = [class_name for class_name in CLASS_ALIASES if counts[class_name] == 0]
    if missing:
        print("CẢNH BÁO: ZIP không có ảnh cho lớp: " + ", ".join(missing))
    print(f"Manifest nguồn: {manifest_path}")
    print(f"Manifest ảnh gốc tham chiếu: {originals_path}")
    print(f"Nhóm theo mã ảnh augmentation: {groups_path}")
    print("pHash khi chia tập vẫn gom thêm các biến đổi gần trùng và kiểm tra rò rỉ.")


if __name__ == "__main__":
    main()
