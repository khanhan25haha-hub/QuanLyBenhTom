"""Independently reconcile all prediction CSVs and publish a truthful release report."""
import base64
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from shrimp_ml.auto_selection import recommend_model
from shrimp_ml.presentation import DATASETS, MODEL_NAMES
from shrimp_ml.registry import get_datasets

RUN_ID = "huan_luyen_2026-11-24"
PROBE_ID = "dinov2_linear_probe"
PROBE_RUN = "dinov2_2026-11-24"
MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0", "densenet121", "vgg16_bn"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    run = ROOT / "experiments" / RUN_ID
    probes = ROOT / "experiments" / PROBE_RUN
    complete = load(run / "completion.json")
    assert complete["completed"] == complete["expected"] == 20 and not complete["failures"]
    rows, verification, chosen = [], [], {}
    registry = get_datasets()
    for dataset in DATASETS:
        available = []
        for model in [*MODELS, PROBE_ID]:
            output = probes / dataset if model == PROBE_ID else run / dataset / model
            report = load(output / ("report.json" if model == PROBE_ID else "test_report.json"))
            assert report["dataset_id"] == dataset and report["model_id"] == model
            metrics = report["test"] if model == PROBE_ID else report
            frame = pd.read_csv(output / "test_predictions.csv", keep_default_na=False)
            classes = report["class_names"]
            correct = int(frame.true_label.eq(frame.predicted_label).sum())
            accuracy = accuracy_score(frame.true_label, frame.predicted_label)
            f1 = f1_score(frame.true_label, frame.predicted_label, labels=classes, average="macro", zero_division=0)
            assert correct == metrics.get("correct", metrics.get("correct_predictions"))
            assert len(frame) == metrics.get("n", metrics.get("test_samples"))
            assert abs(accuracy - metrics["accuracy"]) < 1e-12
            assert abs(f1 - metrics["macro_f1"]) < 1e-12
            matrix = confusion_matrix(frame.true_label, frame.predicted_label, labels=classes)
            assert matrix.tolist() == metrics["confusion_matrix"]
            probabilities = frame[["probability_" + name for name in classes]].to_numpy(dtype=float)
            assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
            assert np.allclose(probabilities.sum(1), 1, atol=1e-5)
            assert np.array_equal(np.asarray(classes)[probabilities.argmax(1)], frame.predicted_label.to_numpy())
            checkpoint = output / ("linear_head.npz" if model == PROBE_ID else "best.pt")
            manifest = ROOT / "reports" / f"{dataset}_split_manifest.csv"
            expected_sha = report.get("split_manifest_sha256") if model == PROBE_ID else report["data_audit"]["manifest_sha256"]
            assert hashlib.sha256(manifest.read_bytes()).hexdigest() == expected_sha
            available.append(model)
            val_f1 = report["validation"]["macro_f1"] if model == PROBE_ID else report["validation_macro_f1"]
            baseline_path = (ROOT / "experiments/dinov2_probe_2026-11-14" / dataset / "report.json" if model == PROBE_ID
                             else ROOT / "experiments/refined_2026-11-12" / dataset / model / "test_report.json")
            baseline = load(baseline_path) if baseline_path.is_file() else None
            old_accuracy = (baseline["test"]["accuracy"] if model == PROBE_ID else baseline["accuracy"]) if baseline else None
            row = {"dataset_id": dataset, "model_id": model, "test_samples": len(frame), "correct_predictions": correct,
                   "test_accuracy": accuracy, "test_error": 1 - accuracy, "test_macro_f1": f1, "validation_macro_f1": val_f1,
                   "prior_accuracy": old_accuracy, "accuracy_change_pp": (accuracy - old_accuracy) * 100 if old_accuracy is not None else None,
                   "actual_epochs": report.get("actual_epochs"), "selected_epoch": report.get("best_epoch"),
                   "test_ms_per_image": report["test_seconds"] / len(frame) * 1000 if "test_seconds" in report else None,
                   "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
            rows.append(row)
            verification.append({"dataset": dataset, "model": model, "prediction_rows": len(frame), "correct": correct,
                                 "accuracy": accuracy, "macro_f1": f1, "probabilities_and_matrix_match": True,
                                 "checkpoint_sha256": row["checkpoint_sha256"], "manifest_sha256": expected_sha})
        model, reason = recommend_model(run, dataset, available, {PROBE_ID: probes / dataset / "report.json"})
        assert reason == "validation_macro_f1"
        chosen[dataset] = {"model_id": model, "reason": reason}
    table = pd.DataFrame(rows)
    table.to_csv(run / "ket_qua_tat_ca_mo_hinh.csv", index=False, encoding="utf-8-sig")
    payload = {"verified_models": len(verification), "checks": verification, "selected_by_validation": chosen,
               "limits": "CSV/report/checkpoint and split integrity checks; no independent clinical validation. D1-D3 test reused. D4 test only 30 source-labelled images."}
    (run / "kiem_chung_ket_qua.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for axis, dataset in zip(axes, DATASETS):
        subset = table[table.dataset_id.eq(dataset)]
        axis.bar(range(6), subset.test_accuracy * 100, color="#148878")
        axis.set_xticks(range(6), ["ResNet", "Mobile", "Efficient", "Dense", "VGG", "DINO"], rotation=50, ha="right")
        axis.set_ylim(0, 100); axis.axhline(90, color="#a44b32", linestyle="--", linewidth=1)
        axis.set_title("D" + str(list(DATASETS).index(dataset) + 1))
        axis.set_ylabel("Test accuracy (%)")
        for i, value in enumerate(subset.test_accuracy * 100): axis.text(i, value + 1, f"{value:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    chart = run / "so_sanh_do_chinh_xac.png"
    fig.savefig(chart, dpi=160); plt.close(fig)
    sections, summary = [], []
    for dataset in DATASETS:
        subset = table[table.dataset_id.eq(dataset)].copy()
        selected = chosen[dataset]["model_id"]
        best = subset[subset.model_id.eq(selected)].iloc[0]
        summary.append({"Bộ dữ liệu": DATASETS[dataset]["title"], "Mô hình tự động": MODEL_NAMES[selected],
                        "Đúng / test": f"{best.correct_predictions}/{best.test_samples}", "Accuracy": f"{best.test_accuracy:.2%}",
                        "Đạt 90% test": "Có trên bộ này" if best.test_accuracy >= .9 else "Chưa đạt"})
        display = pd.DataFrame({"Mô hình": subset.model_id.map(MODEL_NAMES),
            "Đúng / tổng": [f"{row.correct_predictions}/{row.test_samples}" for row in subset.itertuples()],
            "Accuracy test": subset.test_accuracy.map(lambda value: f"{value:.2%}"),
            "Sai số test": subset.test_error.map(lambda value: f"{value:.2%}"),
            "Macro-F1 test": subset.test_macro_f1.map(lambda value: f"{value:.4f}"),
            "Macro-F1 validation": subset.validation_macro_f1.map(lambda value: f"{value:.4f}"),
            "Chênh accuracy so đợt trước": subset.accuracy_change_pp.map(lambda value: "Mới" if pd.isna(value) else f"{value:+.2f} điểm %"),
            "Được tự động chọn": subset.model_id.map(lambda value: "Có" if value == selected else "")})
        source = registry[dataset]
        sections.append(f'<h2>{html.escape(DATASETS[dataset]["title"])}</h2><p>{html.escape(DATASETS[dataset]["about"])}</p><p>Nguồn: <a href="{html.escape(source["source_url"], quote=True)}">{html.escape(source["title"])}</a> · {html.escape(source["license"])}</p>' + display.to_html(index=False, escape=True))
    image_data = base64.b64encode(chart.read_bytes()).decode()
    content = f'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kết quả huấn luyện và kiểm chứng 24/11/2026</title><style>body{{font:15px/1.6 Segoe UI,sans-serif;color:#153b42;margin:35px auto;max-width:1250px;padding:0 20px}}h1,h2{{color:#087f75}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:9px;border:1px solid #c8dcda;text-align:left}}th{{background:#e7f6f2}}.note{{padding:16px;background:#fff2dd;border-left:4px solid #be8a35}}img{{max-width:100%}}</style><h1>Kết quả huấn luyện và kiểm chứng — 24/11/2026</h1><p>20 CNN (5 kiến trúc × 4 bộ) và 4 đầu phân loại DINOv2, từng bộ được giữ riêng. CNN D1–D3 khởi tạo từ đợt 12/11; D4 khởi tạo từ ImageNet. DINOv2 giữ backbone cố định và huấn luyện lại đầu phân loại.</p><p class="note">Không bảo đảm đạt 90% trên mọi bộ. D1–D3 dùng lại test nghiên cứu nên không phải kiểm định mới bên ngoài. D3 dùng nhãn chú thích; D4 dùng nhãn cộng đồng và chỉ có 30 ảnh test. Chưa có xác nhận bệnh bằng xét nghiệm trên từng ảnh D3/D4. Điểm trên ảnh tải lên không phải độ đúng chẩn đoán.</p><h2>Mô hình được chọn cho demo</h2>{pd.DataFrame(summary).to_html(index=False, escape=True)}<p>Chọn theo Macro-F1 validation; hòa điểm ưu tiên log-loss validation thấp hơn, sau đó mã mô hình theo thứ tự cố định. Không chọn kiến trúc bằng test accuracy và không nâng điểm hiển thị. Chênh lệch có thể âm; giữ epoch nguồn nếu tinh chỉnh không cải thiện validation.</p><img src="data:image/png;base64,{image_data}" alt="Accuracy test của 24 mô hình theo bốn bộ riêng">{''.join(sections)}<h2>Kiểm chứng</h2><p>Đối chiếu độc lập 24 CSV dự đoán: số ảnh, số đúng, accuracy, macro-F1, ma trận nhầm lẫn, tổng điểm và argmax đều khớp báo cáo; lưu SHA-256 checkpoint và manifest. Tệp chi tiết: kiem_chung_ket_qua.json và ket_qua_tat_ca_mo_hinh.csv.</p></html>'''
    (run / "KẾT QUẢ HUẤN LUYỆN VÀ KIỂM CHỨNG.html").write_text(content, encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print("PASS: reconciled 24 model prediction files; report saved on D", flush=True)


if __name__ == "__main__": main()
