"""Import the public COCO export as a separate, weak-label D3 image dataset.

The source annotates visible ``white_spot`` regions, not laboratory-confirmed WSSV.
Only images with prawn or white_spot annotations are eligible; empty images include
fish and must never become the negative shrimp class.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import imagehash
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml.paths import ROOT


ARCHIVE = ROOT / "data/raw/source_downloads/candidates/github_sirishma_merged_prawn_wssv_v1.zip"
OUT = ROOT / "data/raw/shrimp_web_curated"
PREFIX = "Merged Prawn and WSSV.v1-merged-416.coco/"
NEGATIVE = "No_White_Spot_Annotated"
POSITIVE = "White_Spot_Annotated"
SOURCE_URL = "https://universe.roboflow.com/prawn-detection/merged-prawn-and-wssv"


def group_id(filename: str) -> str:
    original = re.sub(r"_jpg\.rf\.[0-9a-f]{32}\.jpg$", "", filename, flags=re.I)
    video = re.match(r"(.+?_(?:mp4|mov))[-_]\d+$", original, flags=re.I)
    if video:
        return "video:" + video.group(1).lower()
    return "image:" + original.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(f"D3 đã tồn tại, không ghi đè: {OUT}")
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)

    reference = []
    with (ROOT / "reports/image_audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("sha256") and row.get("phash") and row.get("dataset_id") in {"shrimp_disease_image_bd", "tiger_shrimp_bd"}:
                reference.append((row["sha256"], int(row["phash"], 16)))
    reference_sha = {row[0] for row in reference}
    records = []
    excluded = []
    seen_sha = set()

    with ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        metadata = archive.read(PREFIX + "README.dataset.txt").decode("utf-8")
        if "License: CC BY 4.0" not in metadata or SOURCE_URL not in metadata:
            raise ValueError("Metadata nguồn/giấy phép không khớp archive dự kiến")
        for split in ("train", "valid", "test"):
            root = PREFIX + split + "/"
            coco = json.loads(archive.read(root + "_annotations.coco.json"))
            categories = {item["id"]: item["name"] for item in coco["categories"]}
            if categories.get(1) != "prawn" or categories.get(2) != "white_spot":
                raise ValueError(f"Nhãn COCO không như dự kiến: {categories}")
            labels = defaultdict(set)
            for annotation in coco["annotations"]:
                labels[annotation["image_id"]].add(annotation["category_id"])
            for item in coco["images"]:
                filename = item["file_name"]
                source_path = root + filename
                annotation_ids = labels[item["id"]]
                reason = ""
                if source_path not in names:
                    reason = "missing_image"
                elif not annotation_ids:
                    reason = "no_prawn_or_white_spot_annotation"
                elif re.search(r"fish|carp|cyc[hl]id", filename, flags=re.I):
                    reason = "fish_filename"
                elif 2 not in annotation_ids and re.search(r"white[-_]?spot|whitespot|wssv", filename, flags=re.I):
                    reason = "disease_named_image_without_white_spot_annotation"
                if reason:
                    excluded.append((source_path, reason))
                    continue
                data = archive.read(source_path)
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen_sha:
                    excluded.append((source_path, "exact_duplicate_within_D3"))
                    continue
                with Image.open(io.BytesIO(data)) as image:
                    phash = int(str(imagehash.phash(image.convert("RGB"))), 16)
                if digest in reference_sha or any((phash ^ old_hash).bit_count() <= 4 for _, old_hash in reference):
                    excluded.append((source_path, "exact_or_near_duplicate_D1_D2"))
                    continue
                seen_sha.add(digest)
                class_name = POSITIVE if 2 in annotation_ids else NEGATIVE
                output_name = f"{split}__{filename}"
                records.append((source_path, class_name, output_name, group_id(filename), digest, f"{phash:016x}", data))

        (OUT / "classes" / NEGATIVE).mkdir(parents=True)
        (OUT / "classes" / POSITIVE).mkdir(parents=True)
        for _, class_name, output_name, _, _, _, data in records:
            (OUT / "classes" / class_name / output_name).write_bytes(data)

    with (OUT / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_zip_path", "relative_path", "class_name", "group_id", "sha256", "phash", "source_url", "label_meaning"])
        for source_path, class_name, output_name, group, digest, phash, _ in records:
            writer.writerow([source_path, f"{class_name}/{output_name}", class_name, group, digest, phash, SOURCE_URL, "visible white_spot annotation; not laboratory WSSV diagnosis"])
    with (OUT / "groups.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "group_id"])
        for _, class_name, output_name, group, _, _, _ in records:
            writer.writerow([f"{class_name}/{output_name}", group])
    with (OUT / "excluded.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_zip_path", "reason"])
        writer.writerows(excluded)
    print(f"D3 imported: {len(records)} images; excluded: {len(excluded)}; archive preserved: {args.archive}")


if __name__ == "__main__":
    main()
