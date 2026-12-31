"""Keep this project's runtime caches and temporary files beside the project."""
import os
import tempfile
from pathlib import Path


def configure_runtime():
    root = Path(__file__).resolve().parents[1]
    locations = {
        "TEMP": root / "work" / "tmp", "TMP": root / "work" / "tmp",
        "TORCH_HOME": root / "work" / "torch_cache",
        "MPLCONFIGDIR": root / "work" / "matplotlib_cache",
        "XDG_CACHE_HOME": root / "work" / "cache",
        "HF_HOME": root / "work" / "huggingface",
        "PIP_CACHE_DIR": root / "work" / "pip_cache",
        "CUDA_CACHE_PATH": root / "work" / "cuda_cache",
        "STREAMLIT_CONFIG_DIR": root / ".streamlit_runtime",
    }
    for key, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    tempfile.tempdir = str(locations["TEMP"])


configure_runtime()
