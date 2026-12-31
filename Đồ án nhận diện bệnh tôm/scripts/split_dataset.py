import argparse
import csv
import hashlib
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shrimp_ml.paths import DATA_ROOT, REPORT_ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_images(source: Path):
    records = []
    for class_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    phash = int(str(imagehash.phash(image.convert("RGB"))), 16)
                    dhash = int(str(imagehash.dhash(image.convert("RGB"))), 16)
                records.append(
                    {
                        "path": path,
                        "relative_path": path.relative_to(source).as_posix(),
                        "class_name": class_dir.name,
                        "phash": phash,
                        "dhash": dhash,
                        "sha256": hash_file(path),
                    }
                )
            except (UnidentifiedImageError, OSError) as error:
                print(f"Bỏ ảnh lỗi {path}: {error}")
    return records


def make_groups(records, max_hamming_distance: int, manual_group_ids=None, max_dhash_distance: int = -1):
    union_find = UnionFind(len(records))
    for left in range(len(records)):
        left_hash = records[left]["phash"]
        for right in range(left + 1, len(records)):
            same_file = records[left]["sha256"] == records[right]["sha256"]
            same_class = records[left]["class_name"] == records[right]["class_name"]
            exact_perceptual_match = left_hash == records[right]["phash"]
            perceptually_close = (
                same_class
                and (left_hash ^ records[right]["phash"]).bit_count() <= max_hamming_distance
            )
            dhash_close = (
                max_dhash_distance >= 0
                and same_class
                and (records[left]["dhash"] ^ records[right]["dhash"]).bit_count() <= max_dhash_distance
            )
            if same_file or exact_perceptual_match or perceptually_close or dhash_close:
                union_find.union(left, right)

    if manual_group_ids:
        group_members = defaultdict(list)
        for index, record in enumerate(records):
            group_id = manual_group_ids.get(record["relative_path"])
            if group_id:
                group_members[group_id].append(index)
        for members in group_members.values():
            for index in members[1:]:
                union_find.union(members[0], index)

    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[union_find.find(index)].append(record)

    for items in groups.values():
        supplied_group_ids = sorted(
            {
                manual_group_ids[item["relative_path"]]
                for item in items
                if manual_group_ids and item["relative_path"] in manual_group_ids
            }
        )
        if supplied_group_ids:
            group_id = supplied_group_ids[0]
        else:
            group_id = f"{items[0]['class_name']}:{items[0]['sha256'][:16]}"
        for item in items:
            item["group_id"] = group_id

    conflicts = []
    for group_id, items in groups.items():
        labels = sorted({item["class_name"] for item in items})
        if len(labels) > 1:
            conflicts.append((group_id, labels, [str(item["path"]) for item in items]))
    if conflicts:
        examples = "\n".join(
            f"{labels}: {paths[:4]}" for _, labels, paths in conflicts[:10]
        )
        raise ValueError(
            "Có nhóm ảnh gần trùng nhưng nhãn khác nhau. Hãy rà soát thủ công trước khi chia:\n"
            + examples
        )
    return list(groups.values())


def assign_groups(groups, fractions, seed):
    by_class = defaultdict(list)
    for group in groups:
        class_name = group[0]["class_name"]
        by_class[class_name].append(group)

    rng = random.Random(seed)
    assignment = {}
    fractions_by_split = dict(zip(SPLITS, fractions))
    for class_name, class_groups in by_class.items():
        if len(class_groups) < 3:
            raise ValueError(
                f"Lớp {class_name} chỉ có {len(class_groups)} nhóm ảnh khác biệt; "
                "cần ít nhất 3 nhóm để tách train/val/test."
            )
        rng.shuffle(class_groups)
        class_groups.sort(key=len, reverse=True)
        total_images = sum(len(group) for group in class_groups)
        target = {split: total_images * fraction for split, fraction in fractions_by_split.items()}
        current = {split: 0 for split in SPLITS}
        for group_index, group in enumerate(class_groups):
            remaining = len(class_groups) - group_index
            empty_splits = [split for split in SPLITS if current[split] == 0]
            candidates = empty_splits if remaining <= len(empty_splits) else list(SPLITS)
            size = len(group)

            def score(split):
                return sum(
                    ((current[name] + (size if name == split else 0) - target[name]) / max(total_images, 1)) ** 2
                    for name in SPLITS
                )

            chosen = min(candidates, key=score)
            assignment[id(group)] = chosen
            current[chosen] += size
    return assignment


def main():
    parser = argparse.ArgumentParser(
        description="Create train/val/test folders, keeping perceptually similar images in one split."
    )
    parser.add_argument("--dataset", required=True, help="Dataset ID used by the app/training scripts")
    parser.add_argument("--source", type=Path, required=True, help="Raw root with one directory per class")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--phash-distance", type=int, default=4)
    parser.add_argument("--dhash-distance", type=int, default=-1, help="Optional dHash grouping threshold; -1 disables it")
    parser.add_argument(
        "--groups-csv", type=Path,
        help="CSV thủ công với cột relative_path,group_id để giữ ảnh tăng cường cùng ảnh gốc trong một split.",
    )
    parser.add_argument(
        "--exclude-csv", type=Path,
        help="CSV rà soát thủ công có cột relative_path,reason để loại ảnh lỗi nhãn/trùng khỏi mọi split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        raise ValueError("Tổng train + val + test phải bằng 1.")
    if not args.source.is_dir():
        raise FileNotFoundError(args.source)
    output = DATA_ROOT / args.dataset
    if output.exists():
        raise FileExistsError(
            f"Thư mục đích đã tồn tại: {output}. Hãy đổi dataset ID hoặc tự lưu bản cũ trước khi chạy lại."
        )

    source = args.source.resolve()
    all_records = collect_images(source)
    if not all_records:
        raise ValueError(f"Không tìm thấy ảnh trong {args.source}")
    all_paths = {record["relative_path"] for record in all_records}
    exclusions = {}
    if args.exclude_csv:
        with args.exclude_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                relative_path = Path(row["relative_path"]).as_posix()
                exclusions[relative_path] = row.get("reason", "").strip()
        unknown_exclusions = sorted(set(exclusions) - all_paths)
        if unknown_exclusions:
            raise ValueError(
                f"exclude-csv có đường dẫn không thấy trong --source: {unknown_exclusions[:10]}"
            )
    excluded_records = [record for record in all_records if record["relative_path"] in exclusions]
    records = [record for record in all_records if record["relative_path"] not in exclusions]
    if not records:
        raise ValueError("Sau khi áp dụng exclude-csv không còn ảnh để chia tập.")
    manual_group_ids = {}
    if args.groups_csv:
        with args.groups_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                relative_path = Path(row["relative_path"]).as_posix()
                group_id = row["group_id"].strip()
                if group_id:
                    manual_group_ids[relative_path] = group_id
        unknown_paths = sorted(set(manual_group_ids) - all_paths)
        if unknown_paths:
            raise ValueError(f"groups-csv có đường dẫn không thấy trong --source: {unknown_paths[:10]}")
    groups = make_groups(records, args.phash_distance, manual_group_ids, args.dhash_distance)
    assignment = assign_groups(groups, (args.train, args.val, args.test), args.seed)

    manifest = []
    output_by_hash = {}
    written_count = 0
    for group in groups:
        split = assignment[id(group)]
        for record in group:
            if record["sha256"] in output_by_hash:
                manifest.append(
                    {
                        "dataset_id": args.dataset,
                        "split": split,
                        "class_name": record["class_name"],
                        "group_id": record["group_id"],
                        "source_path": str(record["path"]),
                        "output_path": str(output_by_hash[record["sha256"]]),
                        "sha256": record["sha256"],
                        "phash": format(record["phash"], "016x"),
                        "included": False,
                        "status": "exact_duplicate_removed",
                        "reason": "",
                    }
                )
                continue
            destination_dir = output / split / record["class_name"]
            destination_dir.mkdir(parents=True, exist_ok=True)
            relative_key = record["relative_path"].encode("utf-8")
            source_suffix = hashlib.sha256(relative_key).hexdigest()[:8]
            destination = destination_dir / f"{record['sha256'][:12]}_{source_suffix}_{record['path'].name}"
            shutil.copy2(record["path"], destination)
            output_by_hash[record["sha256"]] = destination
            written_count += 1
            manifest.append(
                {
                    "dataset_id": args.dataset,
                    "split": split,
                    "class_name": record["class_name"],
                    "group_id": record["group_id"],
                    "source_path": str(record["path"]),
                    "output_path": str(destination),
                    "sha256": record["sha256"],
                    "phash": format(record["phash"], "016x"),
                    "included": True,
                    "status": "included",
                    "reason": "",
                }
            )

    for record in excluded_records:
        manifest.append(
            {
                "dataset_id": args.dataset,
                "split": "",
                "class_name": record["class_name"],
                "group_id": "",
                "source_path": str(record["path"]),
                "output_path": "",
                "sha256": record["sha256"],
                "phash": format(record["phash"], "016x"),
                "included": False,
                "status": "excluded_manual_review",
                "reason": exclusions[record["relative_path"]],
            }
        )

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = REPORT_ROOT / f"{args.dataset}_split_manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False, encoding="utf-8-sig")
    print(
        f"Đã quét {len(all_records)} ảnh; loại thủ công {len(excluded_records)} ảnh; "
        f"ghi {written_count} ảnh duy nhất (loại {len(records) - written_count} bản trùng chính xác) "
        f"trong {len(groups)} nhóm tại {output}"
    )
    print(f"Manifest chia tập: {manifest_path}")


if __name__ == "__main__":
    main()
