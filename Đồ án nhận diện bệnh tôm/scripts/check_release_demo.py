"""Run the real Streamlit app with real models, without writing user history."""
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.study_protocol import official_models
from shrimp_ml.registry import get_datasets
from streamlit.testing.v1 import AppTest
import torch


def widget(items, label):
    return next(item for item in items if item.label == label)


def checked(app):
    assert not app.exception, [error.message for error in app.exception]


def main():
    torch.set_num_threads(4)
    image_path = sorted((ROOT / "data/processed/tiger_shrimp_bd/test").rglob("*.jpg"))[0]
    upload = io.BytesIO(image_path.read_bytes())
    upload.name = "anh_kiem_tra_demo.jpg"
    files = []
    def uploader(label, *args, **kwargs):
        return files if label == "Ảnh tôm cần phân tích" else None
    checked_routes = []
    with patch("streamlit.file_uploader", side_effect=uploader), patch("shrimp_ml.casebook.list_cases", return_value=[]), patch("shrimp_ml.casebook.save_case",side_effect=AssertionError("Unexpected write")) as save:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        checked(app)
        assert not widget(app.toggle, "Chọn bộ dữ liệu thủ công").value
        widget(app.toggle, "Tự lưu khi có dự đoán").set_value(False).run()
        files.append(upload)
        app.run()
        checked(app)
        assert app.session_state["analysis_navigation"]=="02 · Kết quả"
        assert len(app.session_state["ai_scans"][1])==1 and app.session_state["ai_scans"][1][0][2] is not None
        assert any("Tôm sú" in h.value or "Tôm thẻ" in h.value for h in app.subheader)
        widget(app.toggle, "Chọn bộ dữ liệu thủ công").set_value(True).run()
        checked(app)
        dataset_options = widget(app.selectbox, "Bộ dữ liệu").options
        assert len(dataset_options) == 3
        assert [label.split(" · ")[0] for label in dataset_options] == ["D1", "D2", "D3"]
        assert all(item.label != "Phiên bản mô hình" for item in app.selectbox)
        assert all(item.label != "Tùy chọn nâng cao · dành cho nghiên cứu" for item in app.expander)
        assert not widget(app.toggle, "Tự lưu khi có dự đoán").value
        checked(app)
        widget(app.button, "Phân tích dấu hiệu").click().run()
        checked(app)
        signature, results, errors = app.session_state["shrimp_result"]
        assert signature[0] == "refined"
        assert app.session_state["analysis_navigation"] == "02 · Kết quả"
        assert not errors and set(results) == {"tiger_shrimp_bd"}
        assert not app.session_state["lookup_cases"]
        for dataset, result in results.items():
            assert abs(sum(value for label, value in result["probabilities"]) - 1) < 1e-5
            assert result["overlay"] is not None and 0 <= result["test_accuracy"] <= 1
            checked_routes.append({"dataset": dataset, "model": result["model_id"], "test_accuracy": result["test_accuracy"]})
        print("PASS: automatic route and manual tiger-species real prediction and Grad-CAM, real test scores, no history writes", flush=True)
        widget(app.selectbox, "Bộ dữ liệu").select("whiteleg_external").run()
        checked(app)
        assert app.session_state["analysis_navigation"]=="02 · Kết quả"
        _, scanned, _, enabled=app.session_state["ai_scans"]
        assert scanned[0][3]=="whiteleg_external" and not enabled
        assert any("Tôm thẻ chân trắng" in h.value for h in app.subheader)
        scores=next(t.value for t in app.dataframe if "Khả năng dự đoán" in t.value.columns)
        assert len(scores)==4 and abs(scores["Điểm mô hình (%)"].sum()-100)<1e-4
        assert any("EfficientNet-B0" in c.value for c in app.caption)
        checked_routes.append({"dataset":"whiteleg_external","model":"efficientnet_b0","version":"D2_dot12"})
        widget(app.selectbox, "Bộ dữ liệu").select("shrimp_web_curated").run()
        widget(app.button, "Phân tích dấu hiệu").click().run()
        checked(app)
        _, results, errors = app.session_state["shrimp_result"]
        assert not errors and set(results) == {"shrimp_web_curated"}
        checked_routes.append({"dataset": "shrimp_web_curated", "model": results["shrimp_web_curated"]["model_id"]})
        assert len(results["shrimp_web_curated"]["probabilities"])==2
        app.session_state["main_navigation"]="🧰 Công cụ"
        app.run()
        checked(app)
        registry = get_datasets()
        for dataset, expected_count in {"tiger_shrimp_bd": 4, "whiteleg_external": 4, "shrimp_web_curated": 2}.items():
            assert dataset in registry
            assert widget(app.selectbox, "Bộ dữ liệu để so sánh").options == dataset_options
            widget(app.selectbox, "Bộ dữ liệu để so sánh").select(dataset).run()
            widget(app.button, "Chạy so sánh 5 mô hình").click().run()
            checked(app)
            _, comparison_rows, failures, rankings, winners = app.session_state["comparison_result"]
            assert len(comparison_rows) == len(rankings) == len(official_models()) == 5 and not failures
            assert all(len(scores) == expected_count and abs(sum(scores.values()) - 1) < 1e-5 for scores in rankings.values())
            assert sum(winners.values()) == 5
            summary = next(item.value for item in app.dataframe if "Điểm trung bình (%)" in item.value.columns)
            assert len(summary) == expected_count and summary["Điểm trung bình (%)"].is_monotonic_decreasing
        save.assert_not_called()
        app.session_state["main_navigation"]="📈 Hiệu năng"
        widget(app.toggle,"Chọn bộ dữ liệu thủ công").set_value(False).run()
        checked(app)
        assert any("Đúng cả hai" in f.value.columns for f in app.dataframe)
        print("PASS: five real models and all learned-label scores for each of three datasets", flush=True)
    report = {"actual_app_test": True, "routes": checked_routes, "three_standardized_dataset_options": True,
              "comparison_five_models_all_datasets": True, "user_history_writes": 0, "image_used": str(image_path.relative_to(ROOT)),
              "note": "UI routing check with one image, not an independent accuracy evaluation."}
    (ROOT / "reports/kiem_tra_demo_3_bo_5_mo_hinh_hien_tai.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
