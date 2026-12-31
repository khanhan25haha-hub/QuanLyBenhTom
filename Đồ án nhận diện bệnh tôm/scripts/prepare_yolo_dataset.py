"""Convert a Roboflow YOLO detection export into image folders for classification.

Images with a single class across all bounding boxes receive a weak image-level
label. Images with multiple classes or no boxes are copied to a review folder.
"""

import argparse
import csv
from datetime import date
import hashlib
import re
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shrimp_ml.paths import DATA_ROOT, REPORT_ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCE_URL = "https://universe.roboflow.com/farheen-syed/shrimp-disease-mtaee"


def class_names_from_yaml(source: Path) -> dict[int, str]:
    config_path = next(
        (path for path in (source / "data.yaml", source / "dataset.yaml") if path.is_file()),
        None,
    )
    if config_path is None:
        raise FileNotFoundError("Không thấy data.yaml hoặc dataset.yaml trong thư mục export.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    names = config.get("names")
    if isinstance(names, list):
        return {index: str(name) for index, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    raise ValueError("Trường 'names' trong YAML phải là list hoặc mapping class_id: class_name.")


def label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_folder_indices = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if not image_folder_indices:
        raise ValueError(f"Đường dẫn ảnh không nằm dưới thư mục images/: {image_path}")
    parts[image_folder_indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def image_classes(label_path: Path, class_names: dict[int, str]) -> set[str]:
    if not label_path.is_file():
        return set()
    found = set()
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        try:
            class_id = int(float(fields[0]))
        except ValueError as error:
            raise ValueError(f"Class ID sai ở {label_path}:{line_number}") from error
        if class_id not in class_names:
            raise ValueError(f"Class ID {class_id} không có trong names của {label_path}")
        found.add(class_names[class_id])
    return found


def stable_name(path: Path, source: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    source_key = hashlib.sha256(
        f"{source.resolve()}:{path.relative_to(source)}".encode("utf-8")
    ).hexdigest()[:8]
    return f"{digest}_{source_key}_{path.name}"


def safe_class_folder(class_name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", class_name).strip(" .")
    if not cleaned:
        raise ValueError(f"Tên lớp không thể dùng làm thư mục: {class_name!r}")
    return cleaned


def load_class_map(path: Path | None) -> dict[tuple[str, str], str]:
    """Load explicit, source-specific class mappings; never infer disease synonyms."""
    if path is None:
        return {}
    mappings: dict[tuple[str, str], str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"source_url", "label_original", "label_canonical"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "class-map CSV cần các cột source_url,label_original,label_canonical."
            )
        for row in reader:
            source_url = (row.get("source_url") or "").strip().rstrip("/")
            original = (row.get("label_original") or "").strip()
            canonical = (row.get("label_canonical") or "").strip()
            if not source_url or not original or not canonical:
                raise ValueError("class-map có dòng thiếu source_url/label_original/label_canonical.")
            key = (source_url, original)
            if key in mappings and mappings[key] != canonical:
                raise ValueError(f"class-map ánh xạ xung đột cho {key}.")
            mappings[key] = canonical
    return mappings


def main():
    parser = argparse.ArgumentParser(
        description="Convert YOLO export images to raw class folders; quarantine ambiguous labels."
    )
    parser.add_argument(
        "--source", type=Path, action="append", required=True,
        help="Thư mục export YOLO đã giải nén; có thể lặp lại để tuyển nhiều nguồn vào riêng Dataset 3.",
    )
    parser.add_argument("--dataset", default="shrimp_web_curated")
    parser.add_argument("--license", action="append", default=[], help="Giấy phép từng nguồn, theo thứ tự --source")
    parser.add_argument("--source-url", action="append", default=[], help="URL từng nguồn, theo thứ tự --source")
    parser.add_argument("--source-author", action="append", default=[], help="Tác giả/tổ chức từng nguồn, theo thứ tự --source")
    parser.add_argument("--source-version", action="append", default=[], help="Phiên bản từng nguồn, theo thứ tự --source")
    parser.add_argument(
        "--class-map", type=Path,
        help="CSV ánh xạ nhãn theo từng source_url; không tự gộp tên lớp gần giống nhau.",
    )
    parser.add_argument(
        "--use-single-class-labels",
        action="store_true",
        help="Chỉ bật sau khi đã rà soát nhãn YOLO; chấp nhận nhãn cộng đồng làm nhãn ảnh yếu.",
    )
    args = parser.parse_args()

    sources = [source.resolve() for source in args.source]
    if any(not source.is_dir() for source in sources):
        raise FileNotFoundError(next(source for source in sources if not source.is_dir()))
    if len(sources) == 1:
        source_urls = args.source_url or [SOURCE_URL]
        if args.license:
            licenses = args.license
        elif not args.source_url:
            licenses = ["CC BY 4.0"]
        else:
            raise ValueError("Nguồn tùy chọn cần khai báo giấy phép bằng --license.")
    else:
        source_urls = args.source_url
        licenses = args.license
    if len(source_urls) != len(sources) or len(licenses) != len(sources):
        raise ValueError("Khi nhập nhiều nguồn, phải khai báo đúng một --source-url và --license cho mỗi --source.")
    source_authors = args.source_author or [""] * len(sources)
    source_versions = args.source_version or [""] * len(sources)
    if len(source_authors) != len(sources) or len(source_versions) != len(sources):
        raise ValueError("Cần khai báo đúng một --source-author/--source-version cho mỗi --source, hoặc bỏ trống toàn bộ.")
    class_mappings = load_class_map(args.class_map)
    source_class_names = [class_names_from_yaml(source) for source in sources]
    available_mapping_keys = {
        (source_url.strip().rstrip("/"), class_name)
        for source_url, class_names in zip(source_urls, source_class_names)
        for class_name in class_names.values()
    }
    selected_source_urls = {source_url.strip().rstrip("/") for source_url in source_urls}
    unknown_mapping_keys = sorted(
        key for key in set(class_mappings) - available_mapping_keys
        if key[0] in selected_source_urls
    )
    if unknown_mapping_keys:
        raise ValueError(
            "class-map có source_url/label_original không có trong các export đã truyền: "
            f"{unknown_mapping_keys[:10]}"
        )
    if len(sources) > 1:
        missing_mapping_keys = sorted(available_mapping_keys - set(class_mappings))
        if missing_mapping_keys:
            raise ValueError(
                "Khi gộp nhiều nguồn vào D3, cần ánh xạ tường minh mọi lớp của từng nguồn "
                f"trong --class-map. Còn thiếu: {missing_mapping_keys[:10]}"
            )

    def canonical_label(source_url: str, original: str) -> str:
        key = (source_url.strip().rstrip("/"), original)
        return class_mappings.get(key, original)

    canonical_spellings: dict[str, str] = {}
    folder_spellings: dict[str, str] = {}
    for source_url, class_names in zip(source_urls, source_class_names):
        for original in class_names.values():
            canonical = canonical_label(source_url, original)
            folder_name = safe_class_folder(canonical)
            folded = canonical.casefold()
            previous = canonical_spellings.get(folded)
            if previous is not None and previous != canonical:
                raise ValueError(
                    f"Tên lớp {previous!r} và {canonical!r} chỉ khác chữ hoa/thường. "
                    "Hãy ánh xạ tường minh về cùng một label_canonical trong --class-map."
                )
            canonical_spellings[folded] = canonical
            folder_key = folder_name.casefold()
            previous_folder_label = folder_spellings.get(folder_key)
            if previous_folder_label is not None and previous_folder_label != canonical:
                raise ValueError(
                    f"Hai nhãn {previous_folder_label!r} và {canonical!r} cùng thành thư mục "
                    f"{folder_name!r}. Hãy ánh xạ tường minh để tránh gộp nhãn ngoài ý muốn."
                )
            folder_spellings[folder_key] = canonical
    raw_root = DATA_ROOT / args.dataset
    review_root = DATA_ROOT / "review" / args.dataset
    if raw_root.exists():
        raise FileExistsError(
            f"Đã có dữ liệu ở {raw_root}; hãy kiểm tra/đổi tên trước khi nhập lại."
        )

    if args.use_single_class_labels:
        raw_root.mkdir(parents=True)
    review_root.mkdir(parents=True, exist_ok=True)
    records = []
    counts = {"assigned": 0, "single_candidates": 0, "multiple_classes": 0, "no_label": 0}
    for source_index, source in enumerate(sources):
        class_names = source_class_names[source_index]
        image_paths = sorted(
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            and any(part.lower() == "images" for part in path.parts)
        )
        if not image_paths:
            raise ValueError(f"Không thấy ảnh dưới thư mục images/: {source}")

        for image_path in image_paths:
            labels = image_classes(label_path_for(image_path), class_names)
            canonical_labels = {
                canonical_label(source_urls[source_index], label) for label in labels
            }
            filename = stable_name(image_path, source)
            original_label = " | ".join(sorted(labels))
            if len(canonical_labels) == 1:
                class_name = next(iter(canonical_labels))
                folder_name = safe_class_folder(class_name)
                if args.use_single_class_labels:
                    target = raw_root / folder_name / filename
                    status = "accepted_weak_yolo_label_after_human_review"
                    counts["assigned"] += 1
                else:
                    target = review_root / "single_class_candidates" / folder_name / filename
                    status = "candidate_single_class_requires_human_review"
                    counts["single_candidates"] += 1
            elif len(canonical_labels) > 1:
                class_name = " | ".join(sorted(canonical_labels))
                target = review_root / "multiple_classes" / filename
                status = "manual_review_multiple_classes"
                counts["multiple_classes"] += 1
            else:
                class_name = ""
                target = review_root / "no_label" / filename
                status = "manual_review_no_label"
                counts["no_label"] += 1
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, target)
            records.append(
                {
                    "dataset_id": args.dataset,
                    "relative_path": str(target.relative_to(DATA_ROOT)).replace("\\", "/"),
                    "source_name": source.name,
                    "source_author": source_authors[source_index],
                    "source_url": source_urls[source_index],
                    "license": licenses[source_index],
                    "source_version": source_versions[source_index],
                    "downloaded_at": date.today().isoformat(),
                    "label_original": original_label,
                    "label_canonical_candidate": class_name if len(canonical_labels) == 1 else "",
                    "label_reviewed": class_name if args.use_single_class_labels and len(canonical_labels) == 1 else "",
                    "review_status": status,
                    "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                    "notes": f"Nhãn cộng đồng từ bounding box YOLO ({source.name}); không phải kết quả xét nghiệm.",
                    "export_relative_path": str(image_path.relative_to(source)).replace("\\", "/"),
                }
            )

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = REPORT_ROOT / f"{args.dataset}_source_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Ảnh nhập vào raw theo lớp: {counts['assigned']}")
    print(f"Ảnh một lớp chờ rà soát: {counts['single_candidates']}")
    print(f"Ảnh nhiều lớp cần rà soát: {counts['multiple_classes']}")
    print(f"Ảnh thiếu nhãn cần rà soát: {counts['no_label']}")
    print(f"Manifest: {manifest_path}")
    print("Chỉ dùng ảnh có nhãn hợp lệ sau rà soát để tạo tập train/val/test.")


if __name__ == "__main__":
    main()
