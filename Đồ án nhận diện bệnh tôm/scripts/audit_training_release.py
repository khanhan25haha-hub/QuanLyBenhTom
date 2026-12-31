"""Verify actual image bytes, labels and group separation before training."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import pandas as pd
from PIL import Image


def main():
    results = {}
    for dataset in ["shrimp_disease_image_bd", "tiger_shrimp_bd", "shrimp_web_curated", "whiteleg_external"]:
        manifest = ROOT / "reports" / f"{dataset}_split_manifest.csv"
        frame = pd.read_csv(manifest, keep_default_na=False)
        frame = frame[frame.status.eq("included") & frame.split.isin(["train", "val", "test"])]
        assert frame.groupby("group_id").split.nunique().max() == 1
        assert frame.groupby("sha256").split.nunique().max() == 1
        paths = set()
        for row in frame.itertuples():
            relative = PureWindowsPath(row.output_path).parts[-3:]
            path = ROOT / "data/processed" / dataset / Path(*relative)
            assert path.is_file(), str(path)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256, str(path)
            assert path.parent.name == row.class_name and path.parent.parent.name == row.split
            with Image.open(path) as image:
                image.verify()
            paths.add(path.resolve())
        disk = {p.resolve() for p in (ROOT / "data/processed" / dataset).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}}
        assert paths == disk
        classes = {split: sorted(frame[frame.split.eq(split)].class_name.unique()) for split in ["train", "val", "test"]}
        assert classes["train"] == classes["val"] == classes["test"]
        results[dataset] = {"images": len(frame), "splits": dict(Counter(frame.split)), "classes": classes["train"],
                            "groups": frame.group_id.nunique(), "sha256_and_group_cross_split_overlap": 0,
                            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                            "image_bytes_and_decoding_verified": True}
        print(dataset, json.dumps(results[dataset], ensure_ascii=False), flush=True)
    output = ROOT / "reports/kiem_tra_du_lieu_2026-11-24.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS: all four datasets verified against current image bytes, labels and manifests; not clinical label validation", flush=True)


if __name__ == "__main__": main()
