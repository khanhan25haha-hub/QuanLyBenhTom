"""Exercise image quality and D-drive CSV persistence without sample diary data."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image

from shrimp_ml import demo_features
from shrimp_ml.paths import ROOT


def main():
    dark = demo_features.assess_image_quality(Image.new("RGB", (128, 128), "black"))
    assert dark["status"] == "Cần xem lại ảnh"
    assert any("Độ phân giải" in note for note in dark["warnings"])
    assert any("tối" in note for note in dark["warnings"])

    temp_root = ROOT / "work" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
        folder = Path(temporary)
        with patch.object(demo_features, "REPORT_DIR", folder):
            report = demo_features.save_report_csv([{"Tên ảnh": "=unsafe", "Điểm": 52.3}], "check.csv")
            saved = pd.read_csv(report, encoding="utf-8-sig")
            assert saved.loc[0, "Tên ảnh"] == "'=unsafe"
            assert saved.loc[0, "Điểm"] == 52.3
        with patch.object(demo_features, "POND_DIARY", folder / "pond.csv"):
            demo_features.append_pond_entry({"Ngày": "2026-11-18", "Mã ao": "A01", "Ghi chú": "+unsafe"})
            saved = pd.read_csv(demo_features.POND_DIARY, encoding="utf-8-sig")
            assert len(saved) == 1
            assert saved.loc[0, "Ghi chú"] == "'+unsafe"
    print("PASS: image quality, CSV export and pond diary storage on drive D")


if __name__ == "__main__":
    main()
