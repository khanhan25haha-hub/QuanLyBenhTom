"""Build a separate, source-labelled D4 from the audited Roboflow ZIP."""
import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.paths import resolve_project_reference

ID = "whiteleg_external"
LABELS = {"0": "D4_IMNV", "1": "D4_TSV", "2": "D4_WSSV", "3": "D4_Healthy"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    reports = ROOT / "reports"
    audit = json.loads((reports / "vanname_v5_audit.json").read_text(encoding="utf-8"))
    archive = resolve_project_reference(audit["archive_path"])
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == audit["archive_sha256"]
    output = ROOT / "data/processed" / ID
    manifest_path = reports / f"{ID}_split_manifest.csv"
    if output.exists() or manifest_path.exists():
        raise FileExistsError("D4 already exists; refuse to overwrite an established split")
    rows = read_csv(reports / "vanname_v5_manifest.csv")
    sources = defaultdict(list)
    for row in rows:
        sources[row["source_name"]].append(row)
    overlap_paths = {r["candidate_path"] for r in read_csv(reports / "vanname_v5_duplicate_candidates.csv") if r["other_dataset"] != "same_archive"}
    excluded, eligible = {}, {}
    for name, group in sources.items():
        classes = {r["class_ids"] for r in group}
        if len(classes) != 1 or next(iter(classes)) not in LABELS:
            excluded[name] = "ambiguous_or_multiple_source_labels"
        elif any(r["zip_path"] in overlap_paths for r in group):
            excluded[name] = "near_or_exact_overlap_with_D1_D2_D3"
        else:
            eligible[name] = group
    # Union every eligible export variant before selecting one representative,
    # so augmentation cannot hide an overlap between two source groups.
    parent = {name: name for name in eligible}
    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name
    selected_rows = [row for group in eligible.values() for row in group]
    for i, left in enumerate(selected_rows):
        for right in selected_rows[:i]:
            if left["source_name"] == right["source_name"]:
                continue
            if left["sha256"] == right["sha256"] or (int(left["phash"], 16) ^ int(right["phash"], 16)).bit_count() <= 4:
                parent[find(left["source_name"])] = find(right["source_name"])
    clusters = defaultdict(list)
    for name in eligible:
        clusters[find(name)].append(name)
    grouped = defaultdict(list)
    for names in clusters.values():
        labels = {eligible[name][0]["class_ids"] for name in names}
        if len(labels) > 1:
            for name in names:
                excluded[name] = "near_duplicate_conflicting_source_labels"
            continue
        grouped[LABELS[next(iter(labels))]].append(sorted(names))
    assignment = {}
    rng = random.Random(20261124)
    for label, groups in sorted(grouped.items()):
        rng.shuffle(groups)
        if len(groups) < 7:
            raise ValueError(f"Not enough independent groups for {label}: {len(groups)}")
        test_count = max(1, round(len(groups) * .15))
        val_count = max(1, round(len(groups) * .15))
        for index, names in enumerate(groups):
            split = "test" if index < test_count else "val" if index < test_count + val_count else "train"
            group_id = "D4:" + hashlib.sha256("|".join(names).encode()).hexdigest()[:16]
            for name in names:
                assignment[name] = (split, label, group_id)
    if len(grouped) != 4:
        raise ValueError("D4 must retain all four source labels")
    manifest = []
    with ZipFile(archive) as zipped:
        for name, (split, label, group_id) in sorted(assignment.items()):
            # First sorted variant, independent of image appearance or model score.
            row = min(eligible[name], key=lambda item: item["zip_path"])
            raw = zipped.read(row["zip_path"])
            assert hashlib.sha256(raw).hexdigest() == row["sha256"]
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
            destination = output / split / label / (hashlib.sha256(name.encode()).hexdigest()[:24] + Path(row["zip_path"]).suffix.lower())
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            manifest.append({"split": split, "class_name": label, "group_id": group_id, "sha256": row["sha256"],
                             "status": "included", "output_path": str(destination), "source_name": name,
                             "zip_path": row["zip_path"], "source_class_id": row["class_ids"], "phash": row["phash"]})
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    result = {"dataset_id": ID, "source_url": audit["source_url"], "archive_sha256": audit["archive_sha256"],
              "license": audit["license_in_archive"], "seed": 20261124,
              "label_status": "Community source labels only; no clinical confirmation and species not verified per image",
              "task": "whole-image classification restricted to unambiguous single-class sources; no relabelling of multilabel images",
              "independence": "D4 is separate, not merged with D1-D3; source-name and pHash <=4 grouping, known D1-D3 overlaps excluded; undetected duplicates remain possible",
              "source_groups_in_archive": len(sources), "export_images_in_archive": len(rows), "retained_images": len(manifest),
              "retained_groups": len({r["group_id"] for r in manifest}),
              "splits": {split: dict(Counter(r["class_name"] for r in manifest if r["split"] == split)) for split in ["train", "val", "test"]},
              "exclusions": dict(sorted(excluded.items())), "excluded_counts": dict(Counter(excluded.values())),
              "representative_policy": "one lexicographically first export image per source name, selected without viewing model performance"}
    (reports / "whiteleg_external_source_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "exclusions"}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
