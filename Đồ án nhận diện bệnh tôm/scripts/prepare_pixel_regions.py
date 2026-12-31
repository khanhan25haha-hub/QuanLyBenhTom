"""Prepare label-free foreground masks for all four fixed datasets on D:."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import pandas as pd
from PIL import Image

DATASETS = ["shrimp_disease_image_bd", "tiger_shrimp_bd", "shrimp_web_curated", "whiteleg_external"]
OUT = ROOT / "reports/pixel_regions_2026-11-25"


def prepare(task):
    from shrimp_ml.pixel_regions import foreground, POLICY
    dataset, relative, expected_sha, group = task
    path = ROOT / "data/processed" / dataset / Path(*PureWindowsPath(relative).parts[-3:])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Source image hash changed: " + str(path))
    target = ROOT / "data/pixel_regions_v1" / dataset / Path(*path.parts[-3:]).with_suffix(".png")
    with Image.open(path) as image:
        rgb, mask, quality = foreground(image)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask * 255).save(target)
    return {"dataset_id": dataset, "split": path.parts[-3], "class_name": path.parts[-2],
            "source_path": str(path.relative_to(ROOT)), "source_sha256": expected_sha, "group_id": group,
            "mask_path": str(target.relative_to(ROOT)), "mask_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "input_policy": POLICY, "estimated_foreground_pixels": int(mask.sum()), **quality}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tasks, manifest_hashes = [], {}
    for dataset in DATASETS:
        path = ROOT / "reports" / f"{dataset}_split_manifest.csv"
        manifest_hashes[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        m = pd.read_csv(path, keep_default_na=False)
        m = m[m.status.eq("included")]
        assert m.groupby("group_id").split.nunique().max() == 1
        assert m.groupby("sha256").split.nunique().max() == 1
        tasks.extend((dataset, row.output_path, row.sha256, row.group_id) for row in m.itertuples())
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(prepare, tasks, chunksize=8), 1):
            rows.append(row)
            if i % 200 == 0 or i == len(tasks):
                progress = {"prepared": i, "expected": len(tasks), "dataset": row["dataset_id"], "seconds": time.perf_counter() - started}
                (OUT / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(json.dumps(progress), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "foreground_manifest.csv", index=False, encoding="utf-8-sig")
    import cv2
    summary = {"prepared": len(rows), "datasets": frame.groupby("dataset_id").size().to_dict(),
               "valid_foreground_estimates": frame.groupby("dataset_id").valid_estimate.sum().to_dict(),
               "fallbacks": int((~frame.valid_estimate).sum()), "split_manifest_sha256": manifest_hashes,
               "labels_used_to_generate_masks": False, "lesion_ground_truth_masks": 0, "iou": None, "dice": None,
               "opencv_version": cv2.__version__, "seconds": time.perf_counter() - started,
               "source": "https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html"}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
