"""Audit or remove only verified redundant copies and regenerable caches on D."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime

REDUNDANT = ["data/raw/shrimp_web_curated_import_v1_unreviewed", "work/tiger_shrimp_bd_split_before_manual_review", "work/shrimp_web_curated_split_v1_overgrouped"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_folder(relative):
    path = ROOT / relative
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Not a regular directory: " + str(path))
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ROOT.resolve()) or resolved == ROOT.resolve():
        raise ValueError("Outside intended project: " + str(resolved))
    for current, directories, files in os.walk(resolved, followlinks=False):
        for name in directories + files:
            entry = Path(current) / name
            if entry.is_symlink() or getattr(entry.lstat(), "st_file_attributes", 0) & 0x400:
                raise ValueError("Refuse links/junctions: " + str(entry))
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    assert ROOT.drive.upper() == "D:"
    existing = [name for name in REDUNDANT if (ROOT / name).is_dir()]
    originals = {}
    for p in (ROOT / "data/raw").rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not any(p.is_relative_to(ROOT / name) for name in REDUNDANT):
            originals.setdefault(digest(p), str(p.relative_to(ROOT)))
    # Excluded images may exist only in an original download archive, which is
    # retained for reproducibility. Verify decompressed bytes, not just filenames.
    for archive in (ROOT / "data/raw/source_downloads").rglob("*.zip"):
        with ZipFile(archive) as zipped:
            for member in zipped.namelist():
                if Path(member).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    sha = hashlib.sha256(zipped.read(member)).hexdigest()
                    originals.setdefault(sha, str(archive.relative_to(ROOT)) + "!/" + member)
    records = []
    for name in existing:
        folder = verified_folder(name)
        images, metadata, size = [], [], 0
        for p in folder.rglob("*"):
            if not p.is_file():
                continue
            size += p.stat().st_size
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                sha = digest(p)
                if sha not in originals:
                    raise ValueError("Image has no preserved byte-identical original: " + str(p))
                images.append({"old": str(p.relative_to(ROOT)), "sha256": sha, "kept": originals[sha]})
            else:
                metadata.append(p)
        entry = {"folder": str(folder), "bytes": size, "verified_image_copies": len(images), "preserved_metadata": [], "images": images}
        if args.apply:
            metadata_root = ROOT / "reports/lich_su_don_dep_2026-11-24" / folder.name
            for p in metadata:
                target = metadata_root / p.relative_to(folder)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
                assert digest(target) == digest(p)
                entry["preserved_metadata"].append(str(target.relative_to(ROOT)))
            shutil.rmtree(folder)  # exact whitelist target resolved and checked above
        records.append(entry)
    cache_records = []
    if args.apply:
        cache_targets = [p for p in ROOT.rglob("__pycache__") if p.is_dir()]
        cache_targets.append(ROOT / "work/pip_cache")
        for target in cache_targets:
            if not target.exists():
                continue
            folder = verified_folder(str(target.relative_to(ROOT)))
            size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            shutil.rmtree(folder)
            cache_records.append({"folder": str(folder), "bytes": size})
        (ROOT / "work/pip_cache").mkdir(parents=True, exist_ok=True)
    result = {"applied": args.apply, "project": str(ROOT), "redundant_copies": records, "regenerable_caches": cache_records,
              "bytes_removed": sum(r["bytes"] for r in records) + sum(r["bytes"] for r in cache_records),
              "protected": "source code, original ZIPs/images, current splits, all checkpoints/reports, real cases, pond diary and document artifacts kept"}
    output = ROOT / "reports" / ("bien_ban_don_dep_2026-11-24.json" if args.apply else "ke_hoach_don_dep_2026-11-24.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"applied": args.apply, "folders": len(records), "bytes": result["bytes_removed"], "MiB": round(result["bytes_removed"] / 1024**2, 2), "report": str(output)}, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
