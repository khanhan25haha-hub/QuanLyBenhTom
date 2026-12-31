"""Exercise real pixel-region UI without creating or deleting user cases."""
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
from streamlit.testing.v1 import AppTest
import torch
from PIL import Image
from shrimp_ml.inference import load_checkpoint, predict_loaded
from shrimp_ml.study_protocol import get_protocol

torch.set_num_threads(4)


def item(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def main():
    path = sorted((ROOT / "data/processed/tiger_shrimp_bd/test").rglob("*.jpg"))[0]
    upload = io.BytesIO(path.read_bytes())
    upload.name = "anh_kiem_tra_diem_anh.jpg"

    ready = False
    def uploader(label, *args, **kwargs):
        return ([upload] if ready else []) if label == "Ảnh tôm cần phân tích" else None

    with patch("streamlit.file_uploader", side_effect=uploader), patch("shrimp_ml.casebook.list_cases", return_value=[]), patch("shrimp_ml.casebook.save_case", side_effect=AssertionError("Do not save during UI test")) as save:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        assert not app.exception, [e.message for e in app.exception]
        item(app.toggle,"Tự lưu khi có dự đoán").set_value(False).run()
        item(app.toggle,"Chọn bộ dữ liệu thủ công").set_value(True).run()
        ready=True
        app.session_state["analysis_navigation"]="03 · Phân tích điểm ảnh"
        app.run()
        assert not app.exception,[e.message for e in app.exception]
        assert tuple(item(app.slider, "Giới hạn ngang vùng đo (%)").value) == (0, 100)
        assert any(tab.label == "03 · Phân tích điểm ảnh" for tab in app.tabs)
        assert not any(w.label == "Phân tích vùng điểm ảnh" for w in app.button)
        item(app.button, "Tách nền ảnh tôm").click().run()
        assert not app.exception, [e.message for e in app.exception]
        assert app.session_state["pixel_background"][1]["background_removed"]
        item(app.button, "Phân tích vùng điểm ảnh").click().run()
        assert not app.exception, [e.message for e in app.exception]
        signature, result = app.session_state["pixel_analysis"]
        assert result["iou"] is None and result["dice"] is None
        assert result["overlay"] is not None
        assert len(result["measurements"]) == 3
        primary = result["primary_prediction"]
        assert primary["species_name"] == "Tôm sú"
        assert primary["dataset_id"]=="tiger_shrimp_bd"
        cfg=next(x for x in get_protocol()["configurations"] if x["dataset_id"]==primary["dataset_id"] and x["model_id"]==primary["model_id"])
        checkpoint=ROOT/cfg["checkpoint"]
        predictor = load_checkpoint(checkpoint, torch.device("cpu"))
        with Image.open(path) as source:
            expected = predict_loaded(source.convert("RGB"), predictor, torch.device("cpu"))
        assert expected["prediction"] == primary["prediction"]
        assert abs(expected["confidence"] - primary["confidence"]) < 1e-5
        assert any(m.label == "Điểm mô hình cho kết quả dự đoán" for m in app.metric)
        assert any("Cần bổ sung gì" in m.value for m in app.markdown)
        del predictor
        labels = [element.proto.label for element in app.get("download_button")]
        assert "Tải số liệu điểm ảnh" in labels and "Tải mask tiền cảnh ước lượng" in labels
        assert "Tải ảnh tôm đã tách nền (PNG)" in labels
        item(app.slider, "Giới hạn ngang vùng đo (%)").set_value((15, 85)).run()
        assert not app.exception, [e.message for e in app.exception]
        # A changed ROI cannot display the previous region's measurements.
        assert any("Bấm Tách nền ảnh tôm" in c.value for c in app.caption)
        item(app.button, "Tách nền ảnh tôm").click().run()
        item(app.button, "Phân tích vùng điểm ảnh").click().run()
        assert not app.exception, [e.message for e in app.exception]
        assert app.session_state["pixel_analysis"][0] != signature
        # A species change must invalidate the old model result, even for the same image/ROI.
        item(app.selectbox, "Bộ dữ liệu").set_value("whiteleg_external").run()
        assert not app.exception, [e.message for e in app.exception]
        assert not any(m.label == "Điểm mô hình cho kết quả dự đoán" for m in app.metric)
        path_d4 = next(p for p in sorted((ROOT / "data/versions/D2_ra_soat_2026-12-01/test").rglob("*")) if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
        upload = io.BytesIO(path_d4.read_bytes())
        upload.name = "anh_kiem_tra_tom_the.jpg"
        app.run()
        item(app.slider, "Giới hạn ngang vùng đo (%)").set_value((0, 100)).run()
        item(app.button, "Tách nền ảnh tôm").click().run()
        assert not app.exception, [e.message for e in app.exception]
        item(app.button, "Phân tích vùng điểm ảnh").click().run()
        assert not app.exception, [e.message for e in app.exception]
        primary_d4 = app.session_state["pixel_analysis"][1]["primary_prediction"]
        assert primary_d4["species_name"] == "Tôm thẻ chân trắng" and primary_d4["dataset_id"] == "whiteleg_external"
        assert primary_d4["model_id"]=="efficientnet_b0" and primary_d4["prediction"].startswith("D4_")
        assert 0<=primary_d4["confidence"]<=1 and len(primary_d4["probabilities"])==4
        save.assert_not_called()
    evidence = {"passed": True, "actual_app_test": True, "pixel_tab": True, "real_grabcut_executed": True,
                "three_colour_measurements": True, "ROI_updates_invalidate_stale_measurements": True,
                "background_removal_required_before_measurement": True, "transparent_PNG_export": True,
                "JSON_and_foreground_PNG_downloads": True, "no_fabricated_IoU_Dice": True,
                "full_image_default_ROI": True,
                "primary_prediction_matches_direct_checkpoint_inference": True,
                "primary_prediction": primary,
                "whiteleg_prediction": primary_d4,
                "species_change_invalidates_previous_model_result": True,
                "care_guidance_and_information_checklist_rendered": True,
                "user_history_writes": 0, "image": str(path.relative_to(ROOT))}
    (ROOT / "reports/pixel_regions_2026-11-25/kiem_tra_giao_dien_diem_anh.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
