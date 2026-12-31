import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shrimp_ml.paths import DATA_ROOT, REPORT_ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class BKTree:
    """Index perceptual hashes so nearby hashes can be found efficiently."""

    def __init__(self):
        self.root = None

    @staticmethod
    def distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, record: dict) -> None:
        if self.root is None:
            self.root = (value, [record], {})
            return
        node = self.root
        while True:
            distance = self.distance(value, node[0])
            if distance == 0:
                node[1].append(record)
                return
            child = node[2].get(distance)
            if child is None:
                node[2][distance] = (value, [record], {})
                return
            node = child

    def search(self, value: int, max_distance: int) -> list[tuple[int, dict]]:
        if self.root is None:
            return []
        matches = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = self.distance(value, node[0])
            if distance <= max_distance:
                matches.extend((distance, record) for record in node[1])
            low, high = distance - max_distance, distance + max_distance
            pending.extend(child for edge, child in node[2].items() if low <= edge <= high)
        return matches


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Audit exact and perceptual image duplicates.")
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--phash-distance", type=int, default=4,
        help="Ngưỡng Hamming pHash để ghi ảnh gần trùng cần rà soát (mặc định 4).",
    )
    args = parser.parse_args()
    if args.phash_distance < 0:
        raise ValueError("--phash-distance phải >= 0.")
    rows = []
    for path in args.root.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(path) as image:
                perceptual_hash = str(imagehash.phash(image.convert("RGB")))
            rows.append(
                {
                    "relative_path": str(path.relative_to(args.root)),
                    "dataset_id": path.relative_to(args.root).parts[0],
                    "sha256": sha256(path),
                    "phash": perceptual_hash,
                }
            )
        except (UnidentifiedImageError, OSError) as error:
            rows.append(
                {
                    "relative_path": str(path.relative_to(args.root)),
                    "dataset_id": path.relative_to(args.root).parts[0],
                    "sha256": "",
                    "phash": "",
                    "error": str(error),
                }
            )

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    output = REPORT_ROOT / "image_audit.csv"
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Quét {len(frame)} ảnh. Báo cáo: {output}")

    for title, column in (("SHA256 trùng chính xác", "sha256"), ("pHash giống hệt", "phash")):
        groups = defaultdict(list)
        for _, row in frame[frame[column].astype(bool)].iterrows():
            groups[row[column]].append(row["relative_path"])
        duplicates = [paths for paths in groups.values() if len(paths) > 1]
        print(f"{title}: {len(duplicates)} nhóm")
        for paths in duplicates[:30]:
            print("  - " + " | ".join(paths))

    tree = BKTree()
    near_pairs = []
    valid_rows = frame[frame["phash"].astype(bool)].to_dict("records")
    for record in valid_rows:
        hash_value = int(record["phash"], 16)
        for distance, previous in tree.search(hash_value, args.phash_distance):
            if record["sha256"] == previous["sha256"]:
                continue
            near_pairs.append(
                {
                    "left_dataset": previous["dataset_id"],
                    "left_path": previous["relative_path"],
                    "right_dataset": record["dataset_id"],
                    "right_path": record["relative_path"],
                    "phash_distance": distance,
                    "same_dataset": previous["dataset_id"] == record["dataset_id"],
                    "same_sha256": False,
                }
            )
        tree.add(hash_value, record)

    near_output = REPORT_ROOT / "image_duplicate_candidates.csv"
    pd.DataFrame(near_pairs).to_csv(near_output, index=False, encoding="utf-8-sig")
    cross_dataset = [pair for pair in near_pairs if not pair["same_dataset"]]
    print(
        f"pHash cách nhau <= {args.phash_distance}: {len(near_pairs)} cặp cần rà; "
        f"trong đó {len(cross_dataset)} cặp khác dataset. Báo cáo: {near_output}"
    )


if __name__ == "__main__":
    main()
