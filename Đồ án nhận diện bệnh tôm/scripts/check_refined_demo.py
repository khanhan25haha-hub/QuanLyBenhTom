"""Exercise automatic demo revision selection with real inference."""
import io
import json
from pathlib import Path
import sys
from contextlib import nullcontext
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml import runtime as _runtime
from shrimp_ml.paths import ROOT, DATA_ROOT
from shrimp_ml.release import get_release

import torch
from streamlit.testing.v1 import AppTest


def select(app, label, value):
    next(widget for widget in app.selectbox if widget.label == label).select(value)


def main():
    torch.set_num_threads(2)
    image_path = next((DATA_ROOT / "tiger_shrimp_bd" / "test").rglob("*.jpg"))
    image = io.BytesIO(image_path.read_bytes())
    image.name = "test.jpg"
    def uploader(label,*a,**kw):
        return [image] if label == "Ảnh tôm cần phân tích" else None
    checked = []
    completion_path = ROOT / "experiments" / get_release(ROOT)["run_id"] / "completion.json"
    is_file = Path.is_file

    def missing_refined_completion(path, *args, **kwargs):
        return path != completion_path and is_file(path, *args, **kwargs)

    for revision in ("refined", "original"):
        release_state = patch.object(Path, "is_file", missing_refined_completion) if revision == "original" else nullcontext()
        with release_state, patch("streamlit.file_uploader", side_effect=uploader), patch("torch.cuda.is_available", return_value=False):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
            assert not app.exception, [x.message for x in app.exception]
            next(widget for widget in app.toggle if widget.label == "Tự lưu nhật ký mỗi lần phân tích").set_value(False).run()
            select(app, "Bộ dữ liệu", "tiger_shrimp_bd")
            app.run()
            next(button for button in app.button if button.label == "Phân tích dấu hiệu").click().run()
            assert not app.exception, [x.message for x in app.exception]
            signature, results, errors = app.session_state["shrimp_result"]
            assert signature[0] == revision
            assert not errors, errors
            assert set(results) == {"tiger_shrimp_bd"}
            for dataset_id, result in results.items():
                assert abs(sum(p for _, p in result["probabilities"]) - 1) < 1e-5
                assert result["overlay"] is not None
                assert 0 <= result["test_accuracy"] <= 1
                assert result["temperature"] >= 1
                checked.append({"revision": revision, "dataset": dataset_id,
                                "temperature": result["temperature"], "prediction": result["prediction"]})
            select(app, "Bộ dữ liệu", "whiteleg_external")
            app.run()
            # Changing scope invalidates the previous results until another analysis.
            assert not app.exception
            assert not any(m.label=="Điểm mô hình cho kết quả dự đoán" for m in app.metric)
    (ROOT / "experiments" / "refined_2026-11-12" / "demo_verification.json").write_text(
        json.dumps({"actual_inference_routes": checked, "stale_result_guard": True}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("PASS: automatic refined and original fallback routes, real prediction and Grad-CAM, stale-result guard")


if __name__ == "__main__":
    main()
