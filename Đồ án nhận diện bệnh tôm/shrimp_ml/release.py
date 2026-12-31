"""Read the completed demo release without activating an unfinished training run."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

BASE_DATASETS = ("shrimp_disease_image_bd", "tiger_shrimp_bd", "shrimp_web_curated")
EXTERNAL_DATASET = "whiteleg_external"


@lru_cache(maxsize=64)
def _file_digest(path: Path, mtime_ns: int, size: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid_cnn_override(experiments: Path, dataset: str, override: dict) -> bool:
    try:
        model = override["default_model"]
        relative = Path(override["cnn_run_dir"])
        if model not in {"resnet18", "mobilenet_v3_small", "efficientnet_b0", "densenet121", "vgg16_bn"}:
            return False
        run = (experiments / relative).resolve()
        if relative.is_absolute() or run == experiments or not run.is_relative_to(experiments):
            return False
        status = json.loads((run / "completion.json").read_text(encoding="utf8"))
        if status.get("failures") or not status.get("completed") or status["completed"] != status.get("expected"):
            return False
        folder = run / dataset / model
        report = json.loads((folder / "test_report.json").read_text(encoding="utf8"))
        if (report.get("dataset_id"), report.get("model_id")) != (dataset, model):
            return False
        checkpoint = folder / "best.pt"
        stat = checkpoint.stat()
        return _file_digest(checkpoint, stat.st_mtime_ns, stat.st_size) == override["checkpoint_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def get_release(root: Path) -> dict:
    fallback = {"run_id": "refined_2026-11-12", "name": "Tinh chỉnh · 12/11/2026", "datasets": list(BASE_DATASETS), "probe_run_id": "dinov2_probe_2026-11-14"}
    path = root / "config/demo_release.json"
    if not path.is_file():
        return fallback
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        run_id = value["run_id"]
        if Path(run_id).name != run_id:
            return fallback
        if value.get("protocol") == "3x5":
            from .study_protocol import get_protocol
            plan = get_protocol()
            if value["datasets"] != plan["datasets"] or value["models"] != plan["models"]:
                raise RuntimeError("Cấu hình demo và nghiên cứu khác nhau.")
            for row in plan["configurations"]:
                for key in ("checkpoint", "report"):
                    p = root / row[key]
                    if not p.is_file():
                        raise RuntimeError(f"Thiếu tệp chính thức {p}")
                    stat = p.stat()
                    if _file_digest(p, stat.st_mtime_ns, stat.st_size) != row[key+"_sha256"]:
                        raise RuntimeError(f"Tệp chính thức đã thay đổi {p}")
            return value
        run = root / "experiments" / run_id
        completion = json.loads((run / "completion.json").read_text(encoding="utf-8"))
        if completion.get("failures") or completion.get("completed") != completion.get("expected"):
            return fallback
        if not value.get("datasets") or not all((run / dataset / model / "best.pt").is_file()
            for dataset in value["datasets"] for model in ["resnet18", "mobilenet_v3_small", "efficientnet_b0", "densenet121", "vgg16_bn"]):
            return fallback
        # A dataset-specific probe is released only with a complete run and
        # matching identity. An incomplete experiment cannot replace a model.
        overrides = {}
        for dataset, override in value.get("dataset_overrides", {}).items():
            if dataset not in value["datasets"] or not isinstance(override, dict):
                continue
            if "cnn_run_dir" in override:
                if _valid_cnn_override((root / "experiments").resolve(), dataset, override):
                    overrides[dataset] = override
                continue
            probe_run = override.get("probe_run_id", "")
            if not probe_run or Path(probe_run).name != probe_run:
                continue
            directory = root / "experiments" / probe_run
            try:
                status = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
                report = json.loads((directory / dataset / "report.json").read_text(encoding="utf-8"))
                if (status.get("failures") or status.get("completed") != status.get("expected")
                    or not status.get("completed") or report.get("dataset_id") != dataset
                    or report.get("model_id") != "dinov2_linear_probe"
                    or not (directory / dataset / "linear_head.npz").is_file()):
                    continue
                if override.get("head_sha256") and hashlib.sha256((directory / dataset / "linear_head.npz").read_bytes()).hexdigest() != override["head_sha256"]:
                    continue
            except (OSError, ValueError, TypeError):
                continue
            overrides[dataset] = override
        value["dataset_overrides"] = overrides
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return fallback


def probe_run_root(root: Path, dataset: str, release: dict | None = None) -> Path:
    release = release if release is not None else get_release(root)
    override = release.get("dataset_overrides", {}).get(dataset, {})
    return root / "experiments" / override.get("probe_run_id", release.get("probe_run_id", "dinov2_probe_2026-11-14"))
