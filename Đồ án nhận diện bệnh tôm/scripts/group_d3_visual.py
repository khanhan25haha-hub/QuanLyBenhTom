"""Conservatively group visually similar positive D3 web images for split safety.

The COCO export repeats photographs with different crops and watermarks. pHash
and dHash alone miss some of these; ImageNet ResNet18 embeddings connect likely
variants. This grouping is deliberately conservative and is not a disease model.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import models
from torchvision.models import ResNet18_Weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml.paths import ROOT
from scripts.prepare_merged_prawn_wssv import group_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosine-threshold", type=float, default=0.84)
    args = parser.parse_args()
    if not 0 < args.cosine_threshold < 1:
        raise ValueError("cosine threshold must be between 0 and 1")
    raw = ROOT / "data/raw/shrimp_web_curated"
    destination = raw / "groups_visual.csv"
    if destination.exists():
        raise FileExistsError(f"Không ghi đè: {destination}")
    with (raw / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    positives = [row for row in rows if row["class_name"] == "White_Spot_Annotated"]

    os.environ.setdefault("TORCH_HOME", str(ROOT / "work" / "torch_cache"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(device).eval()
    model.fc = torch.nn.Identity()
    transform = weights.transforms()
    vectors = []
    with torch.inference_mode():
        for row in positives:
            with Image.open(raw / "classes" / row["relative_path"]) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            vector = model(tensor).cpu()[0]
            vectors.append(vector / vector.norm())
    similarity = torch.stack(vectors) @ torch.stack(vectors).T
    parent = list(range(len(positives)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(positives)):
        for right in range(left + 1, len(positives)):
            if float(similarity[left, right]) >= args.cosine_threshold:
                parent[find(right)] = find(left)

    visual_groups = {
        row["relative_path"]: f"visual:{find(index):04d}"
        for index, row in enumerate(positives)
    }
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "group_id"])
        for row in rows:
            writer.writerow([
                row["relative_path"],
                visual_groups.get(row["relative_path"], group_id(Path(row["source_zip_path"]).name)),
            ])
    print(f"D3 positive images: {len(positives)}; visual groups: {len(set(visual_groups.values()))}; output: {destination}")


if __name__ == "__main__":
    main()
