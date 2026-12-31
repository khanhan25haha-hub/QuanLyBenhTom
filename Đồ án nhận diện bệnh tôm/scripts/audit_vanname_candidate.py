"""Audit the public whiteleg-shrimp YOLOv8 export without changing source images."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import imagehash
import yaml
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shrimp_ml.paths import REPORT_ROOT, ROOT

DEFAULT_ARCHIVE = ROOT / "data" / "raw" / "source_downloads" / "candidates" / "deteksi_penyakit_udang_vanname_v5_yolov8.zip"
SOURCE_URL = "https://universe.roboflow.com/tes-rcphs/deteksi-penyakit-udang-vanname/dataset/5"
SPLITS = ("train", "valid", "test")


def source_name(filename: str) -> str:
    return re.sub(r"\.rf\.[^.]+$", "", Path(filename).stem)


def reference_hashes(path: Path) -> list[dict]:
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("sha256") and row.get("phash")]
    else:
        rows = []
    seen = {row["relative_path"].replace("\\", "/") for row in rows}
    processed = ROOT / "data" / "processed"
    for image_path in processed.rglob("*"):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        relative = image_path.relative_to(processed).as_posix()
        if relative in seen:
            continue
        with Image.open(image_path) as image:
            phash = str(imagehash.phash(image.convert("RGB")))
        rows.append({"relative_path": relative, "dataset_id": relative.split("/")[0],
                     "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(), "phash": phash})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--reference-audit", type=Path, default=REPORT_ROOT / "image_audit.csv")
    args = parser.parse_args()
    archive = args.archive.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)

    rows = []
    invalid = []
    with ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"ZIP chứa tệp lỗi: {bad}")
        members = set(z.namelist())
        cfg = yaml.safe_load(z.read("data.yaml"))
        names = cfg["names"]
        for split in SPLITS:
            images = sorted(name for name in members if name.startswith(f"{split}/images/")
                            and name.lower().endswith((".jpg", ".jpeg", ".png")))
            for name in images:
                label_path = f"{split}/labels/{Path(name).stem}.txt"
                labels = []
                if label_path not in members:
                    invalid.append({"path": name, "issue": "missing_label_file"})
                else:
                    for line_number, line in enumerate(z.read(label_path).decode("utf-8-sig").splitlines(), 1):
                        if not line.strip():
                            continue
                        parts = line.split()
                        try:
                            class_id = int(parts[0])
                            box = [float(value) for value in parts[1:]]
                            if len(box) != 4 or not (0 <= class_id < len(names)) or not all(0 <= value <= 1 for value in box):
                                raise ValueError("class/box outside expected YOLO range")
                            labels.append(class_id)
                        except (ValueError, IndexError) as exc:
                            invalid.append({"path": label_path, "issue": f"line {line_number}: {exc}"})
                raw = z.read(name)
                try:
                    with Image.open(io.BytesIO(raw)) as image:
                        phash = str(imagehash.phash(image.convert("RGB")))
                except (UnidentifiedImageError, OSError) as exc:
                    invalid.append({"path": name, "issue": f"unreadable image: {exc}"})
                    phash = ""
                rows.append({
                    "zip_path": name, "split": split, "source_name": source_name(name),
                    "class_ids": ";".join(str(value) for value in sorted(set(labels))),
                    "box_count": len(labels), "image_label_status": "single" if len(set(labels)) == 1 else
                    ("multiple" if labels else "unlabeled"),
                    "sha256": hashlib.sha256(raw).hexdigest(), "phash": phash,
                })

    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source_name"]].append(row)
    source_splits = Counter(";".join(sorted({row["split"] for row in group})) for group in by_source.values())
    source_labels = Counter(";".join(sorted({row["class_ids"] for row in group})) for group in by_source.values())
    inconsistent_sources = [name for name, group in by_source.items() if len({row["class_ids"] for row in group}) > 1]
    cross_split = []
    for i, left in enumerate(rows):
        if not left["phash"]:
            continue
        left_hash = int(left["phash"], 16)
        for right in rows[:i]:
            if right["split"] == left["split"] or not right["phash"]:
                continue
            distance = (left_hash ^ int(right["phash"], 16)).bit_count()
            if left["sha256"] == right["sha256"] or distance <= 4:
                cross_split.append({"candidate_path": left["zip_path"], "other_path": right["zip_path"],
                                    "other_dataset": "same_archive", "phash_distance": distance,
                                    "exact_duplicate": left["sha256"] == right["sha256"]})

    references = reference_hashes(args.reference_audit)
    cross_dataset = []
    for row in rows:
        if not row["phash"]:
            continue
        value = int(row["phash"], 16)
        for ref in references:
            distance = (value ^ int(ref["phash"], 16)).bit_count()
            if row["sha256"] == ref["sha256"] or distance <= 4:
                cross_dataset.append({"candidate_path": row["zip_path"], "other_path": ref["relative_path"],
                                      "other_dataset": ref["dataset_id"], "phash_distance": distance,
                                      "exact_duplicate": row["sha256"] == ref["sha256"]})

    summary = {
        "source_url": SOURCE_URL,
        "archive_path": str(archive),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "license_in_archive": "CC BY 4.0",
        "annotation_type": "YOLOv8 object detection; bounding boxes are not laboratory diagnoses",
        "class_names": names,
        "images_total": len(rows),
        "images_by_split": dict(Counter(row["split"] for row in rows)),
        "image_label_status": dict(Counter(row["image_label_status"] for row in rows)),
        "image_class_counts_including_multiple": dict(Counter(class_id for row in rows for class_id in row["class_ids"].split(";") if class_id)),
        "unique_source_names": len(by_source),
        "source_splits": dict(source_splits),
        "source_label_patterns": dict(source_labels),
        "sources_with_inconsistent_class_sets": len(inconsistent_sources),
        "sources_with_multiple_class_boxes": sum(any(row["image_label_status"] == "multiple" for row in group)
                                                 for group in by_source.values()),
        "invalid_entries": invalid,
        "near_or_exact_duplicates_across_splits": len(cross_split),
        "near_or_exact_duplicates_vs_existing_datasets": len(cross_dataset),
        "unique_candidate_sources_near_existing_datasets": len({source_name(pair["candidate_path"])
                                                                 for pair in cross_dataset}),
        "reference_audit_path": str(args.reference_audit.resolve()) if references else None,
        "reference_images_compared": len(references),
        "clinical_label_validation": "Not reported by source; do not claim pathogen-confirmed labels.",
        "training_decision": "candidate_only_pending_expert_review",
    }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = REPORT_ROOT / "vanname_v5_manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pairs = REPORT_ROOT / "vanname_v5_duplicate_candidates.csv"
    with pairs.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_path", "other_path", "other_dataset", "phash_distance", "exact_duplicate"])
        writer.writeheader()
        writer.writerows(cross_split + cross_dataset)
    output = REPORT_ROOT / "vanname_v5_audit.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Manifest: {manifest}\nDuplicate review: {pairs}\nSummary: {output}")


if __name__ == "__main__":
    main()
