"""Small, auditable utilities for the Streamlit demo workflows."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .paths import ROOT


REPORT_DIR = ROOT / "reports" / "demo_exports"
POND_DIARY = ROOT / "reports" / "pond_diary.csv"


def read_image(raw: bytes) -> Image.Image:
    """Apply orientation without resampling; each model owns its input resize."""
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image


def assess_image_quality(image: Image.Image) -> dict:
    """Flag basic capture problems; this does not judge shrimp health."""
    sample = image.convert("L")
    sample.thumbnail((384, 384))
    pixels = np.asarray(sample, dtype=np.float32) / 255.0
    brightness = float(pixels.mean())
    contrast = float(pixels.std())
    warnings = []
    if min(image.size) < 224:
        warnings.append("Độ phân giải thấp: cạnh ngắn dưới 224 px.")
    if brightness < 0.18:
        warnings.append("Ảnh khá tối; nên chụp lại ở nơi sáng đều.")
    elif brightness > 0.88:
        warnings.append("Ảnh quá sáng; một số chi tiết có thể bị mất.")
    if contrast < 0.08:
        warnings.append("Tương phản thấp; dấu hiệu trên vỏ hoặc mang có thể khó nhìn.")
    return {
        "width": image.width, "height": image.height,
        "brightness": brightness, "contrast": contrast,
        "warnings": warnings,
        "status": "Cần xem lại ảnh" if warnings else "Không thấy lỗi cơ bản về sáng, tương phản và kích thước",
    }


def save_report_csv(rows: list[dict], name: str) -> Path:
    """Save a compact report under the project on drive D."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / name
    _safe_csv_frame(pd.DataFrame(rows)).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _safe_csv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Prevent user supplied names/notes from becoming formulas in Excel."""
    safe = frame.copy()
    for column in safe.select_dtypes(include="object").columns:
        safe[column] = safe[column].map(
            lambda value: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value
        )
    return safe


def append_pond_entry(entry: dict) -> None:
    POND_DIARY.parent.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(POND_DIARY, encoding="utf-8-sig") if POND_DIARY.is_file() else pd.DataFrame()
    combined = pd.concat([previous, pd.DataFrame([entry])], ignore_index=True)
    _safe_csv_frame(combined).to_csv(POND_DIARY, index=False, encoding="utf-8-sig")
