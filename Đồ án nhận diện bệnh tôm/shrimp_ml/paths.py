import os
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[1]
# Keep downloaded pretrained weights on D: with the project by default.
os.environ.setdefault("TORCH_HOME", str(ROOT / "work" / "torch_cache"))
CONFIG_PATH = ROOT / "config" / "datasets.yaml"
DATA_ROOT = ROOT / "data" / "processed"
MODEL_ROOT = ROOT / "models"
REPORT_ROOT = ROOT / "reports"


def resolve_project_reference(value: str) -> Path:
    """Locate files referenced by older audits after a project-folder rename."""
    original = Path(value)
    if original.resolve().is_relative_to(ROOT.resolve()) and original.is_file():
        return original
    parts = PureWindowsPath(value).parts
    for index, part in enumerate(parts):
        if part in {"data", "models", "experiments", "reports", "docs", "work"}:
            candidate = ROOT.joinpath(*parts[index:])
            if candidate.is_file() and candidate.resolve().is_relative_to(ROOT.resolve()):
                return candidate
    return ROOT / original.name


def ensure_output_dirs() -> None:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
