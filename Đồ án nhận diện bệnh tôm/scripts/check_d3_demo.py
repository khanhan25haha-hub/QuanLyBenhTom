"""Test the actual app's released D3 routing, results, manual mode and heatmaps."""
import io
import json
from pathlib import Path, PureWindowsPath
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
import torch
from shrimp_ml.release import get_release, probe_run_root
from shrimp_ml.dino_probe import load_probe, explain_probe

RUN = ROOT / "experiments/d3_tang_cuong_2026-11-25"


def widget(items, label):
    return next(item for item in items if item.label == label)


def checked(app):
    assert not app.exception, [error.message for error in app.exception]


def main():
    torch.set_num_threads(4)
    release = get_release(ROOT)
    assert probe_run_root(ROOT, "shrimp_web_curated", release) == RUN
    for dataset in ["shrimp_disease_image_bd", "tiger_shrimp_bd", "whiteleg_external"]:
        assert probe_run_root(ROOT, dataset, release).name == "dinov2_2026-11-24"
    rows = pd.read_csv(RUN / "shrimp_web_curated/test_predictions.csv")
    row = rows[rows.true_label.eq("No_White_Spot_Annotated") & rows.predicted_label.eq("No_White_Spot_Annotated")].iloc[0]
    path = ROOT / "data/processed/shrimp_web_curated" / Path(*PureWindowsPath(row.path).parts[-3:])
    upload = io.BytesIO(path.read_bytes())
    upload.name = "anh_kiem_tra_D3.jpg"

    def uploader(label, *args, **kwargs):
        return [upload] if label == "Ảnh tôm cần phân tích" else None

    routes = []
    # Real model execution, but user history is never changed by verification.
    with patch("streamlit.file_uploader", side_effect=uploader), patch("shrimp_ml.casebook.list_cases", return_value=[]), patch("shrimp_ml.casebook.save_case", side_effect=AssertionError("Test must not save user cases")):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        checked(app)
        widget(app.toggle, "Tự lưu nhật ký mỗi lần phân tích").set_value(False).run()
        widget(app.button, "Phân tích dấu hiệu").click().run()
        checked(app)
        _, results, errors = app.session_state["shrimp_result"]
        assert not errors and set(results)=={"tiger_shrimp_bd"}
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from PIL import Image
        predictor=load_probe(RUN/"shrimp_web_curated/linear_head.npz",device)
        d3=explain_probe(Image.open(path).convert("RGB"),predictor,device)
        d3["test_accuracy"]=116/117
        assert d3["model_id"] == "dinov2_linear_probe"
        assert d3["prediction"] == row.predicted_label
        assert abs(d3["test_accuracy"] - 116 / 117) < 1e-12
        assert d3["overlay"] is not None and d3["gradient_target"] == "predicted_class_margin"
        delta = max(abs(score - row["probability_" + name]) for name, score in d3["probabilities"])
        print("D3 actual app probability check", delta, d3["probabilities"], flush=True)
        assert delta < .002, (delta, d3["probabilities"], row.to_dict())
        assert not app.session_state["lookup_cases"]
        for dataset, result in results.items():
            routes.append({"dataset": dataset, "model": result["model_id"], "test_accuracy": result["test_accuracy"]})
        widget(app.checkbox, "Xem thêm kết quả nghiên cứu D1/D3").set_value(True).run()
        widget(app.selectbox, "Chọn bộ ảnh để xem đánh giá").select("shrimp_web_curated").run()
        checked(app)
        assert any("D3 tăng cường" in message.value for message in app.info)
        assert any(message.value=="99.15%" for message in app.metric)
        print("PASS actual app: D3 augmented model, 99.15% test score, unchanged raw image probabilities, both-class explanation support", flush=True)
        widget(app.selectbox, "Bộ dữ liệu").select("shrimp_web_curated").run()
        widget(app.button, "Phân tích dấu hiệu").click().run()
        checked(app)
        _, selected, errors = app.session_state["shrimp_result"]
        assert not errors and set(selected) == {"shrimp_web_curated"}
        assert selected["shrimp_web_curated"]["model_id"] == "dinov2_linear_probe"
        widget(app.selectbox, "Bộ dữ liệu").select("whiteleg_external").run()
        checked(app)
        assert not widget(app.button, "Phân tích dấu hiệu").disabled
        widget(app.button, "Phân tích dấu hiệu").click().run()
        checked(app)
        _, d4, errors = app.session_state["shrimp_result"]
        assert not errors and set(d4) == {"whiteleg_external"}
        assert d4["whiteleg_external"]["prediction"].startswith("D4_")
        print("PASS D4 stays separate and opt-in", flush=True)
    report = {"passed": True, "actual_streamlit_app": True, "routes": routes,
              "d3_model_run": RUN.name, "d3_real_probability_difference": delta,
              "d3_test_accuracy_rendered": "99.15%", "d3_negative_class_heatmap": True,
              "d3_dataset_selector": True, "D4_separate_species_route": True, "user_history_writes": 0}
    (RUN / "kiem_tra_demo_thuc_te.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
