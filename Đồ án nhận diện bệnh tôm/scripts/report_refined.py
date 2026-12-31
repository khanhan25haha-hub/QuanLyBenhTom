"""Build a readable, self-contained report from completed refinement experiments."""
import argparse
import base64
import html
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml import runtime as _runtime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

from shrimp_ml.paths import ROOT
from shrimp_ml.train_refined import DATASET_IDS

NAMES = {
    "shrimp_disease_image_bd": "D1 · Bệnh tôm, chưa xác nhận loài theo ảnh",
    "tiger_shrimp_bd": "D2 · Tôm sú (TigerShrimpBD)",
    "shrimp_web_curated": "D3 · Dấu hiệu đốm trắng, nhãn yếu",
}
MODELS = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3-Small",
          "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet121", "vgg16_bn": "VGG16-BN"}


def image_html(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    image = io.BytesIO()
    fig.savefig(image, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return '<img alt="Biểu đồ kết quả huấn luyện" src="data:image/png;base64,' + base64.b64encode(image.getvalue()).decode() + '">'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="refined_2026-11-12")
    args = parser.parse_args()
    run = ROOT / "experiments" / args.run_id
    current = pd.read_csv(run / "model_comparison.csv")
    baseline = pd.read_csv(run / "baseline_comparison.csv")
    comparison = current.merge(baseline[["dataset_id", "model_id", "test_accuracy", "test_macro_f1"]],
                               on=["dataset_id", "model_id"], suffixes=("_new", "_old"), validate="one_to_one")
    comparison["accuracy_change_pp"] = 100 * (comparison.test_accuracy_new - comparison.test_accuracy_old)
    comparison["macro_f1_change_pp"] = 100 * (comparison.test_macro_f1_new - comparison.test_macro_f1_old)
    comparison.to_csv(run / "before_after.csv", index=False, encoding="utf-8-sig")
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    markdown = ["# Kết quả tinh chỉnh mô hình bệnh tôm", "",
        f"Đợt: {args.run_id}. Hoàn thành {len(current)}/15 cấu hình (3 bộ × 5 kiến trúc).", "",
        "Accuracy = số ảnh dự đoán đúng / tổng ảnh test. Macro-F1 cân bằng vai trò của từng nhãn.", "",
        "Ba bộ dữ liệu vẫn riêng biệt. Không thêm ảnh Internet mới vào đợt này vì chưa xác minh được nguồn ảnh bệnh bổ sung có nhãn loài phù hợp.", "",
        "**Giới hạn:** test được giữ lại từ lần nghiên cứu trước, không phải kiểm định độc lập mới. D2 có ảnh tăng cường nên 524 ảnh test không tương đương 524 cá thể độc lập. D3 có 117 ảnh nhưng chỉ 25 nhóm nguồn. Các tỷ lệ này không phải xác suất mắc bệnh của một ảnh thực tế.", "",
        "**Phạm vi loài:** chỉ D2 được nguồn công bố xác nhận tôm sú. Chưa có kết quả kiểm định riêng cho tôm thẻ chân trắng. D3 là nhãn có/không được đánh dấu đốm trắng; không thay thế xác nhận WSSV.", "",
        "## Phương pháp", "",
        "Tiếp tục học từ checkpoint cũ; lấy mẫu cân bằng lớp và nhóm ảnh; warmup lớp cuối 1 epoch; cố định thống kê BatchNorm; learning rate backbone 0,00002 / lớp cuối 0,0001; AdamW, cosine schedule, label smoothing 0,05, mixed precision, gradient clipping. Tối đa 16 epoch bổ sung, early stopping sau tối thiểu 6 epoch và 5 epoch không cải thiện. Chọn checkpoint bằng Macro-F1 validation, hòa điểm thì chọn NLL thấp hơn. Epoch 0 nghĩa là giữ bản cũ vì tinh chỉnh không cải thiện tiêu chí validation.", "",
        "Nhiệt độ T từ 1 đến 5 được chọn chỉ trên validation để làm mềm điểm dự đoán. Việc này không đổi nhãn argmax/accuracy và không bảo đảm hiệu chỉnh tốt trên nguồn ảnh khác.", ""]
    content = ["<h1>Kết quả tinh chỉnh mô hình bệnh tôm</h1>",
        f"<p>Đợt {html.escape(args.run_id)} · <b>{len(current)}/15 cấu hình đã hoàn thành</b></p>",
        "<div class='notice'>Accuracy là tỷ lệ dự đoán đúng trên tập test của dự án. Test đã dùng trong lần nghiên cứu trước; chưa phải kiểm định ngoài thực tế. Chỉ D2 có nguồn xác nhận tôm sú. Chưa đủ dữ liệu xác nhận để công bố mô hình riêng cho tôm thẻ chân trắng.</div>",
        "<p>Ba bộ giữ riêng. Không thêm ảnh Internet chưa xác minh vào huấn luyện. D3 dùng nhãn dấu hiệu đốm trắng, không phải WSSV được xét nghiệm.</p>",
        "<p>Đã thêm cân bằng nhóm/lớp, tinh chỉnh từ trọng số cũ, learning rate riêng cho backbone/lớp cuối, warmup, cố định BatchNorm, giảm learning rate, label smoothing và early stopping. Checkpoint được chọn bằng validation; test chỉ dùng để báo cáo.</p>"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, dataset in zip(axes, DATASET_IDS):
        sub = comparison[comparison.dataset_id == dataset]
        x = np.arange(len(sub))
        ax.bar(x - 0.18, sub.test_accuracy_old * 100, width=0.36, label="Bản cũ", color="#96a9bb")
        ax.bar(x + 0.18, sub.test_accuracy_new * 100, width=0.36, label="Sau tinh chỉnh", color="#008a88")
        ax.set_xticks(x, [MODELS[m] for m in sub.model_id], rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Accuracy trên test (%)")
        ax.set_title(NAMES[dataset].split(" · ")[0])
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    content.append(image_html(fig, figures / "accuracy_before_after.png"))
    markdown += ["![So sánh accuracy](figures/accuracy_before_after.png)", ""]
    reliability_fig, reliability_axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, dataset in zip(reliability_axes, DATASET_IDS):
        ax.plot([0, 1], [0, 1], "--", color="#8899a0", label="Điểm = tỷ lệ đúng")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Điểm dự đoán trung bình",
               ylabel="Tỷ lệ đúng thực tế trong nhóm điểm", title=NAMES[dataset].split(" · ")[0])
        ax.grid(alpha=0.2)
    for dataset in DATASET_IDS:
        sub = comparison[comparison.dataset_id == dataset]
        if sub.empty:
            continue
        markdown += [f"## {NAMES[dataset]}", "",
            "| Mô hình | Đúng/tổng | Accuracy cũ | Accuracy mới | Chênh lệch | Macro-F1 mới | Epoch chọn / đã chạy |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        content.append(f"<h2>{html.escape(NAMES[dataset])}</h2><table><thead><tr><th>Mô hình</th><th>Đúng/tổng</th><th>Accuracy cũ</th><th>Accuracy mới</th><th>Thay đổi</th><th>Macro-F1 mới</th><th>Epoch chọn / đã chạy</th></tr></thead><tbody>")
        reports = []
        for row in sub.itertuples():
            values = [MODELS[row.model_id], f"{row.correct_predictions}/{row.test_samples}",
                      f"{100*row.test_accuracy_old:.2f}%", f"{100*row.test_accuracy_new:.2f}%",
                      f"{row.accuracy_change_pp:+.2f} điểm %", f"{100*row.test_macro_f1_new:.2f}%",
                      f"{row.best_epoch}/{row.actual_epochs}"]
            markdown.append("| " + " | ".join(values) + " |")
            content.append("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in values) + "</tr>")
            reports.append(json.loads((run / dataset / row.model_id / "test_report.json").read_text(encoding="utf-8")))
        content.append("</tbody></table>")
        markdown.append("")
        reference = pd.read_csv(run / dataset / reports[0]["model_id"] / "test_predictions.csv")
        majority_label = reference.true_label.value_counts().index[0]
        majority_accuracy = float(reference.true_label.eq(majority_label).mean())
        majority_f1 = float(f1_score(reference.true_label, [majority_label] * len(reference),
                                     average="macro", zero_division=0))
        baseline_text = (f"Mốc đối chiếu đơn giản: luôn đoán lớp nhiều nhất ({majority_label}) "
                         f"đạt accuracy {majority_accuracy*100:.2f}% và Macro-F1 {majority_f1*100:.2f}%.")
        if dataset == "shrimp_web_curated":
            baseline_text += " D3 lệch lớp mạnh; phải xem Macro-F1, recall và số báo động giả, không chỉ accuracy."
        content.append(f"<div class='notice'>{html.escape(baseline_text)}</div>")
        markdown += [baseline_text, ""]
        selected = max(reports, key=lambda r: (r["validation_macro_f1"], -r["validation_nll"]))
        ci = selected["group_bootstrap_accuracy_ci95"]
        detail = (f"Mô hình đại diện chọn bằng validation: {MODELS[selected['model_id']]}. "
                  f"Accuracy {selected['accuracy']*100:.2f}%; Macro-F1 {selected['macro_f1']*100:.2f}%. "
                  f"Khoảng bootstrap 95% theo nhóm ảnh cho accuracy: {ci[0]*100:.2f}–{ci[1]*100:.2f}%. "
                  "Khoảng này chỉ mô tả biến động trên các nhóm test hiện có, không đo độ tin cậy ngoài thực tế.")
        markdown += [detail, ""]
        content.append(f"<p>{html.escape(detail)}</p>")
        class_rows = []
        for label in selected["class_names"]:
            metric = selected["class_report"][label]
            class_rows.append({"Nhãn": label, "Số ảnh test": int(metric["support"]),
                               "Precision (%)": round(100*metric["precision"], 2),
                               "Recall (%)": round(100*metric["recall"], 2),
                               "F1 (%)": round(100*metric["f1-score"], 2)})
        content.append(pd.DataFrame(class_rows).to_html(index=False, border=0))
        pd.DataFrame(class_rows).to_csv(run / dataset / "selected_model_class_metrics.csv", index=False, encoding="utf-8-sig")
        fig, axes = plt.subplots(1, len(reports), figsize=(4*len(reports), 4.4), squeeze=False)
        for ax, report in zip(axes[0], reports):
            cm = np.asarray(report["confusion_matrix"])
            ax.imshow(cm, cmap="Blues")
            for (i, j), value in np.ndenumerate(cm):
                ax.text(j, i, str(value), ha="center", va="center", color="white" if value > cm.max()/2 else "black")
            labels = [s.replace("_Annotated", "").replace("No_White_Spot", "No annotation").replace("White_Spot", "White spot") for s in report["class_names"]]
            ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8)
            ax.set_yticks(range(len(labels)), labels, fontsize=8)
            ax.set_xlabel("Dự đoán")
            ax.set_ylabel("Nhãn dữ liệu")
            ax.set_title(MODELS[report["model_id"]], fontsize=11)
        fig.tight_layout()
        content.append(image_html(fig, figures / f"{dataset}_confusion.png"))
        markdown += [f"![Ma trận nhầm lẫn](figures/{dataset}_confusion.png)", ""]
        errors = pd.read_csv(run / dataset / selected["model_id"] / "test_predictions.csv")
        columns = [f"probability_{label}" for label in selected["class_names"]]
        errors["confidence"] = errors[columns].max(axis=1)
        ax = reliability_axes[list(DATASET_IDS).index(dataset)]
        confidence = errors["confidence"].to_numpy()
        correctness = errors.true_label.eq(errors.predicted_label).to_numpy()
        bin_index = np.clip((confidence * 10).astype(int), 0, 9)
        points = [(confidence[bin_index == b].mean(), correctness[bin_index == b].mean(),
                   int((bin_index == b).sum())) for b in range(10) if (bin_index == b).any()]
        ax.plot([p[0] for p in points], [p[1] for p in points], "o-", color="#008a88", label=MODELS[selected["model_id"]])
        for x, y, n in points:
            ax.annotate(f"n={n}", (x, y), xytext=(0, 7), textcoords="offset points", fontsize=7, ha="center")
        ax.legend(fontsize=8, loc="lower right")
        errors = errors[errors.true_label != errors.predicted_label].sort_values("confidence", ascending=False)
        # One image per source group, so augmented variants do not fill the gallery.
        errors = errors.drop_duplicates("group_id").head(6)
        if not errors.empty:
            fig, axes = plt.subplots(2, 3, figsize=(14, 9))
            for ax in axes.flat:
                ax.axis("off")
            for ax, error in zip(axes.flat, errors.itertuples()):
                with Image.open(error.path) as source_image:
                    preview = source_image.convert("RGB")
                    preview.thumbnail((480, 400))
                ax.imshow(preview)
                label = error.true_label.replace("_Annotated", "")
                prediction = error.predicted_label.replace("_Annotated", "")
                ax.set_title(f"Nhãn: {label}\nDự đoán: {prediction} ({error.confidence:.1%})", fontsize=10)
            fig.suptitle("Ví dụ dự đoán sai trên test · mô hình đại diện chọn bằng validation", fontsize=14)
            fig.tight_layout()
            content.append("<h3>Ảnh còn bị nhầm</h3><p>Các ảnh thuộc những nhóm nguồn khác nhau; nhãn bên dưới lấy từ bộ dữ liệu. Điểm cao vẫn có thể dự đoán sai.</p>")
            content.append(image_html(fig, figures / f"{dataset}_errors.png"))
            markdown += [f"![Ảnh còn bị nhầm](figures/{dataset}_errors.png)", ""]
    reliability_fig.tight_layout()
    content.append("<h2>Điểm cao có tương ứng với dự đoán đúng?</h2><p>Chia các dự đoán test thành khoảng điểm 10%. Điểm nằm dưới đường chéo biểu thị mô hình tự tin cao hơn tỷ lệ đúng quan sát. Một số nhóm có rất ít ảnh, cần đọc cùng số n.</p>")
    content.append(image_html(reliability_fig, figures / "confidence_reliability.png"))
    markdown += ["![Điểm và tỷ lệ đúng](figures/confidence_reliability.png)", ""]
    content.append("<h2>Cách đọc và sử dụng</h2><p>Epoch chọn bằng 0: bản tinh chỉnh không vượt tiêu chí validation, hệ thống giữ checkpoint cũ. Accuracy giảm trên test vẫn được công bố, không thay bằng số train/validation. Điểm phần trăm trong demo là điểm mô hình; nhiệt độ hiệu chỉnh bằng validation không biến nó thành xác suất mắc bệnh đã kiểm chứng.</p><p>D1/D3 chưa xác nhận loài từng ảnh. D3 có ảnh video lặp và khác biệt nguồn giữa các lớp; có 117 ảnh test nhưng chỉ 25 nhóm. D2 có 524 ảnh test gồm các biến thể tăng cường từ 154 nhóm. Cần bổ sung ảnh bệnh được chuyên gia xác nhận theo loài, trại, cá thể và một test ngoài nguồn hiện tại trước khi kết luận dùng thực tế.</p><p>Các bản gốc nằm trong models/ và reports/. Bản mới, nhật ký từng epoch, dự đoán từng ảnh, ma trận nhầm lẫn và cấu hình tái lập nằm cùng thư mục với báo cáo này.</p>")
    page = "<!doctype html><html lang='vi'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Kết quả huấn luyện bệnh tôm</title><style>body{font:16px/1.6 system-ui;margin:0;background:#e9f2f4;color:#16333e}main{max-width:1350px;margin:30px auto;padding:30px;background:#fff;border-radius:18px}h1,h2{color:#006968}h2{margin-top:40px}table{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px}td,th{padding:12px;text-align:left;border-bottom:1px solid #cddde1}th{background:#d8efec}img{width:100%;height:auto}.notice{padding:20px;background:#fff1cf;border-left:6px solid #b77300;border-radius:8px} @media(max-width:800px){main{padding:14px;margin:10px}table{font-size:11px}td,th{padding:5px}}</style><main>" + "".join(content) + "</main></html>"
    (run / "KET_QUA_HUAN_LUYEN.html").write_text(page, encoding="utf-8")
    (run / "KET_QUA_HUAN_LUYEN.md").write_text("\n".join(markdown), encoding="utf-8")
    print(comparison[["dataset_id", "model_id", "test_accuracy_old", "test_accuracy_new", "test_macro_f1_new", "accuracy_change_pp"]].to_string(index=False))
    print(run / "KET_QUA_HUAN_LUYEN.html")


if __name__ == "__main__":
    main()
