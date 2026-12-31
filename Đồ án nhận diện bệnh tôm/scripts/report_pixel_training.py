"""Publish measured tables and a Vietnamese report after all twenty checks pass."""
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
from PIL import Image
from shrimp_ml.auto_selection import recommend_model
from shrimp_ml.presentation import MODEL_NAMES
from shrimp_ml.pixel_regions import analyse_pixels
from shrimp_ml.train_refined import DATASET_IDS
from shrimp_ml.model_zoo import MODEL_IDS

RUN = ROOT / "experiments/huan_luyen_diem_anh_2026-11-25"
DATA_NAMES = {key: f"D{i + 1}" for i, key in enumerate(DATASET_IDS)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def embed(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    audit = read(RUN / "KIỂM CHỨNG 20 MÔ HÌNH.json")
    assert audit["passed"] and audit["verified_configurations"] == 20
    masks = read(ROOT / "reports/pixel_regions_2026-11-25/summary.json")
    region_ui = read(ROOT / "reports/pixel_regions_2026-11-25/kiem_tra_giao_dien_diem_anh.json")
    assert region_ui["passed"]
    rows, selections = [], []
    for dataset in DATASET_IDS:
        for model in MODEL_IDS:
            current = read(RUN / dataset / model / "test_report.json")
            previous = read(ROOT / "experiments/huan_luyen_2026-11-24" / dataset / model / "test_report.json")
            rows.append({"Bộ": DATA_NAMES[dataset], "Kiến trúc": MODEL_NAMES[model],
                         "Đúng": current["correct_predictions"], "Ảnh test": current["test_samples"],
                         "Accuracy RGB + mask": current["accuracy"], "Macro-F1": current["macro_f1"],
                         "Accuracy RGB trước": previous["accuracy"],
                         "Chênh lệch (điểm %)": (current["accuracy"] - previous["accuracy"]) * 100,
                         "Epoch đã chạy": current["actual_epochs"], "Epoch chọn": current["best_epoch"],
                         "Checkpoint dùng kênh mask học được": current["foreground_channel_weight_norm"] > 0})
        selected, reason = recommend_model(RUN, dataset, list(MODEL_IDS))
        score = read(RUN / dataset / selected / "test_report.json")
        selections.append({"dataset_id": dataset, "model_id": selected, "reason": reason,
                           "accuracy": score["accuracy"], "correct": score["correct_predictions"], "n": score["test_samples"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(RUN / "BẢNG KẾT QUẢ 20 MÔ HÌNH.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(RUN / "LỰA CHỌN CNN THEO VALIDATION.csv", index=False, encoding="utf-8-sig")
    values = np.asarray([[read(RUN / dataset / model / "test_report.json")["accuracy"] * 100 for model in MODEL_IDS] for dataset in DATASET_IDS])
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    picture = ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu")
    ax.set_yticks(range(4), ["D1 · Tôm nuôi", "D2 · Tôm sú", "D3 · Chú thích đốm trắng", "D4 · Tôm thẻ theo nhãn nguồn"])
    ax.set_xticks(range(5), ["ResNet18", "MobileNetV3", "EfficientNet-B0", "DenseNet121", "VGG16-BN"], rotation=12)
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f"{values[i, j]:.2f}%", ha="center", va="center", color="white" if values[i, j] >= 65 else "black")
    ax.set_title("Accuracy test của 20 CNN · RGB + tiền cảnh ước lượng\nMỗi bộ giữ test riêng; test nghiên cứu đã dùng lại", pad=16)
    fig.colorbar(picture, ax=ax, label="Accuracy (%)", shrink=.8)
    chart = RUN / "BIỂU ĐỒ 20 MÔ HÌNH.png"
    fig.savefig(chart, dpi=155)
    plt.close(fig)
    example = sorted((ROOT / "data/processed/tiger_shrimp_bd/test").rglob("*.jpg"))[0]
    with Image.open(example) as source:
        original = source.convert("RGB")
    pixel = analyse_pixels(original)
    illustration = RUN / "MINH HỌA ĐIỂM ẢNH.png"
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")
    for ax, image, title in zip(axes, [original, pixel["foreground_image"], pixel["overlay"]],
                                ["Ảnh gốc", "Tiền cảnh ước lượng", "Vùng màu gợi ý, chưa là tổn thương"]):
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("Xanh ngọc: sáng · Hồng: sắc đỏ · Vàng: tối · Viền xanh: tiền cảnh", fontsize=11)
    fig.savefig(illustration, dpi=150)
    plt.close(fig)
    display = frame.copy()
    for column in ["Accuracy RGB + mask", "Macro-F1", "Accuracy RGB trước"]:
        display[column] = display[column].map(lambda value: f"{value:.2%}")
    display["Chênh lệch (điểm %)"] = display["Chênh lệch (điểm %)"].map(lambda value: f"{value:+.2f}")
    display["Checkpoint dùng kênh mask học được"] = display["Checkpoint dùng kênh mask học được"].map({True: "Có", False: "Chưa; chỉ dùng RGB"})
    table = display.to_html(index=False, border=0)
    learned = int(frame["Checkpoint dùng kênh mask học được"].sum())
    epochs = int(frame["Epoch đã chạy"].sum())
    summaries = "".join(f"<li><strong>{DATA_NAMES[r['dataset_id']]}</strong>: {html.escape(MODEL_NAMES[r['model_id']])}; {r['correct']}/{r['n']} = {r['accuracy']:.2%}, chọn theo validation.</li>" for r in selections)
    dino = read(ROOT / "experiments/d3_tang_cuong_2026-11-25/shrimp_web_curated/report.json")
    primary = [dict(row) for row in selections]
    for row in primary:
        if row["dataset_id"] == "shrimp_web_curated":
            row.update(model_id="dinov2_linear_probe", reason="reviewed_augmented_DINOv2_release",
                       accuracy=dino["test"]["accuracy"], correct=dino["test"]["correct"], n=dino["test"]["n"])
    primary_frame = pd.DataFrame([{"Bộ": DATA_NAMES[row["dataset_id"]],
        "Mô hình chính": "DINOv2 tăng cường" if row["dataset_id"] == "shrimp_web_curated" else MODEL_NAMES[row["model_id"]],
        "Ảnh đúng": row["correct"], "Ảnh test": row["n"], "Accuracy": row["accuracy"]} for row in primary])
    primary_frame.to_csv(RUN / "KẾT QUẢ CHÍNH D1 D2 D3 D4.csv", index=False, encoding="utf-8-sig")
    primary_display = primary_frame.copy()
    primary_display["Accuracy"] = primary_display.Accuracy.map(lambda value: f"{value:.2%}")
    primary_table = primary_display.to_html(index=False, border=0)
    fig, ax = plt.subplots(figsize=(9.5, 4.6), layout="constrained")
    bars = ax.bar(primary_frame["Bộ"], primary_frame.Accuracy * 100, color=["#367b91", "#367b91", "#13846d", "#367b91"])
    ax.bar_label(bars, labels=[f"{r['correct']}/{r['n']} · {r['accuracy']:.2%}" for r in primary], padding=6)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy test (%)")
    ax.set_title("Kết quả chính của demo · D3 dùng DINOv2 tăng cường\nMỗi bộ có nguồn và nhãn riêng; test nghiên cứu đã dùng lại", fontsize=12)
    primary_chart = RUN / "BIỂU ĐỒ KẾT QUẢ CHÍNH.png"
    fig.savefig(primary_chart, dpi=155)
    plt.close(fig)
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kết quả 20 mô hình và điểm ảnh · 25/11/2026</title>
<style>body{{margin:0;background:#09212b;color:#edf9fc;font:16px/1.65 'Segoe UI',sans-serif}}main{{max-width:1400px;margin:auto;padding:32px 22px}}h1{{font-size:34px;line-height:1.3}}h2{{color:#82e3cf;margin-top:34px}}a{{color:#9bd4ff}}.note{{padding:18px;background:#3b331e;border-left:4px solid #eac26b;border-radius:8px}}.cards{{display:flex;gap:15px;flex-wrap:wrap}}.card{{flex:1;min-width:170px;padding:18px;background:#123b47;border:1px solid #34736c;border-radius:12px}}.big{{font-size:30px;font-weight:700;color:#83e4d2}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #32606c}}th{{background:#174350}}img{{max-width:100%;border-radius:10px;background:white}}code{{overflow-wrap:anywhere}}li{{margin-bottom:10px}}</style>
<main><p>ĐỒ ÁN 2 · HUẤN LUYỆN ĐIỂM ẢNH · 25/11/2026</p><h1>Kết quả 20 CNN và phân tích vùng ảnh</h1>
<div class="cards"><div class="card">Cấu hình đã huấn luyện / kiểm chứng<div class="big">20 / 20</div>5 kiến trúc × 4 bộ riêng</div><div class="card">Ảnh gốc giữ nguyên<div class="big">5.689</div>3984 train · 863 val · 842 test</div><div class="card">Epoch cập nhật đã chạy<div class="big">{epochs}</div>Chọn checkpoint bằng validation</div><div class="card">Checkpoint có kênh mask học được<div class="big">{learned} / 20</div>Các bản còn lại chưa dùng kênh mask học được; checkpoint chọn bằng validation</div></div>
<p class="note">Đây là phân loại RGB cộng tiền cảnh ước lượng và đo màu theo pixel. Chưa huấn luyện phân đoạn tổn thương có giám sát vì các tệp hiện có không có mask tổn thương chuẩn. Không có điểm Dice/IoU bệnh. Test nghiên cứu đã dùng lại, chưa xác nhận lâm sàng hoặc độ đúng trên nguồn ngoài.</p>
<h2>Kết quả chính dùng để trình bày</h2><p><strong>D3 chính thức: DINOv2 tăng cường · {dino['test']['correct']}/{dino['test']['n']} = {dino['test']['accuracy']:.2%}</strong>, Macro-F1 {dino['test']['macro_f1']:.2%}. Đây là bản D3 đang dùng trong demo. Bộ dữ liệu và hai nhãn D3 giữ nguyên; thay mô hình suy luận.</p><img alt="Kết quả chính của bốn bộ, D3 dùng DINOv2 tăng cường" src="{embed(primary_chart)}"><div class="scroll">{primary_table}</div>
<details><summary><strong>Phụ lục nghiên cứu · Kết quả 20 CNN để so sánh</strong></summary><h2>Kết quả thật của từng CNN</h2><img alt="Accuracy test của 20 CNN" src="{embed(chart)}"><div class="scroll">{table}</div>
<p>Không loại cấu hình thấp hoặc ảnh dự đoán sai để tăng điểm. Cột trước/sau dùng cùng bộ test và cùng nhãn cho từng bộ. Không lấy trung bình accuracy của các bộ có nhãn khác nhau để báo một độ chính xác chung.</p>
<h2>Lựa chọn CNN theo validation trong thí nghiệm</h2><ul>{summaries}</ul><p>D3 trong bảng CNN là kết quả đối chiếu của các kiến trúc CNN. Phần trình bày chính dùng DINOv2 tăng cường; số 99,15% không phải điểm CNN hoặc điểm phân đoạn pixel.</p></details>
<h2>Phần điểm ảnh hoạt động như thế nào?</h2><img alt="Ví dụ tiền cảnh và vùng màu gợi ý" src="{embed(illustration)}"><ol><li>GrabCut nhận vùng khởi tạo, ước lượng tiền cảnh trên lưới 224 × 224. Không sử dụng nhãn bệnh hoặc hộp bệnh trong việc tạo mask.</li><li>CNN nhận 4 kênh: RGB chuẩn hóa ImageNet và mask tiền cảnh 0/1. Kênh thứ tư khởi tạo bằng 0, ba kênh RGB khởi tạo từ checkpoint riêng tương ứng của đợt 24/11. Tăng cường hình học đồng thời trên ảnh và mask; chỉ tăng cường tập train.</li><li>Tách nền trước khi đo vùng sáng có tương phản cục bộ, sắc đỏ và vùng tối; bỏ viền 1 pixel, tính tương phản cục bộ chỉ trong tiền cảnh và lọc cụm nhiễu nhỏ. Màu sắc và số cụm không chứng minh đó là đốm bệnh.</li><li>Giao diện có khung điều chỉnh vùng đo, ảnh tiền cảnh, overlay vùng màu và nút tải JSON/PNG. Tỷ lệ = pixel vùng màu / pixel tiền cảnh ước lượng × 100, không phải xác suất hoặc mức độ nhiễm bệnh.</li></ol>
<p>Có {masks['fallbacks']} ảnh không đạt điều kiện diện tích tiền cảnh: dùng mask trung tính để giữ đủ dữ liệu; không loại ảnh khỏi test. Với ảnh người dùng không tách được tiền cảnh, giao diện yêu cầu chỉnh vùng và ẩn tỷ lệ. Các mask có diện tích hợp lệ vẫn có thể chứa bàn tay/nền hoặc bỏ sót tôm; cần người quan sát kiểm tra.</p>
<h2>Huấn luyện và kiểm chứng</h2><ul><li>Chạy tối đa 10 epoch/cấu hình, ít nhất 4, early stopping với patience 4. Epoch đầu cập nhật head; các epoch tiếp theo cập nhật backbone và kênh mask, đóng băng thống kê BN. AdamW, LR backbone 0,00002 / head 0,0001, cosine LR, label smoothing 0,05, AMP và gradient clipping. Cân bằng mẫu theo nhóm/lớp trong train.</li><li>Chọn checkpoint bằng Macro-F1 validation, hòa điểm ưu tiên NLL validation thấp hơn. Giữ epoch 0 nếu chưa cải thiện. Nhiệt độ chỉ chọn trên validation và từ 1 đến 5; không ép tăng điểm tự tin.</li><li>Đã kiểm tra SHA-256 của 5.689 ảnh khi chuẩn bị mask; group và SHA không trùng giữa split trong từng bộ. Train/val/test được giữ nguyên, D4 tách riêng và giữ giới hạn nhãn cộng đồng.</li><li>Kiểm chứng lại {audit['classification_predictions_checked']} dòng dự đoán của 20 cấu hình: nhãn, tổng điểm, argmax, accuracy, Macro-F1 và ma trận nhầm lẫn khớp báo cáo.</li><li>Đã nạp thật 20 checkpoint và suy luận từng lớp nguồn, kiểm tra tiền xử lý cache/live khớp, đối chiếu điểm và nhãn với CSV, tạo Grad-CAM và đo thời gian gồm GrabCut. Sai khác nhỏ theo kích thước batch GPU được lưu trong biên bản.</li><li>Kiểm thử giao diện điểm ảnh thật và phép thử tổng hợp cho ROI, tỷ lệ pixel, fallback, đầu vào 4 kênh và gradient; các phép thử tổng hợp không phải xác thực bệnh.</li></ul>
<h2>Tệp và cách chạy</h2><p>Thư mục chính: <code>D:\\Đồ Án 2\\Đồ án nhận diện bệnh tôm</code>. Mở <code>D:\\Đồ Án 2\\MỞ WEBSITE ĐỒ ÁN.cmd</code> hoặc cấu hình PyCharm <strong>Chạy đồ án nhận diện bệnh tôm</strong>. Tải ảnh → <strong>03 · Phân tích điểm ảnh</strong> → chỉnh khung → <strong>Tách nền ảnh tôm</strong> → kiểm tra ảnh PNG trong suốt → bấm Phân tích vùng điểm ảnh. Tab Hiệu năng có tiến trình và báo cáo.</p><ul><li><a href="BẢNG KẾT QUẢ 20 MÔ HÌNH.csv">Bảng kết quả đầy đủ</a></li><li><a href="KIỂM CHỨNG 20 MÔ HÌNH.json">Biên bản kiểm chứng checkpoint và suy luận</a></li><li><a href="LỰA CHỌN CNN THEO VALIDATION.csv">Lựa chọn CNN theo validation</a></li><li><a href="../../reports/pixel_regions_2026-11-25/annotation_audit.json">Audit nhãn vùng hiện có</a></li><li><a href="../../reports/pixel_regions_2026-11-25/foreground_manifest.csv">Manifest ảnh và mask tiền cảnh</a></li></ul>
<h2>Phát triển phân đoạn tổn thương thực sự</h2><p>Cần bổ sung mask ranh giới tôm và dấu hiệu trên ảnh gốc có rà soát chuyên môn; nhãn tác nhân bệnh cần bằng chứng phù hợp. Sau đó huấn luyện mô hình như U-Net và đánh giá IoU/Dice trên mask giữ riêng theo nhóm nguồn. Hộp chữ nhật, ngưỡng màu hoặc Grad-CAM không được tự coi là mask bệnh chuẩn.</p><p>Nguồn phương pháp: <a href="https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html">OpenCV GrabCut</a> · <a href="https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html">OpenCV HSV</a> · <a href="https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/">U-Net</a>.</p></main></html>"""
    target = RUN / "KẾT QUẢ 20 MÔ HÌNH VÀ ĐIỂM ẢNH.html"
    target.write_text(page, encoding="utf-8")
    text = "# Huấn luyện 20 CNN và phân tích điểm ảnh · 25/11/2026\n\n"
    text += f"Đã chạy và kiểm chứng 20/20 cấu hình, tổng {epochs} epoch. {learned}/20 checkpoint được chọn có trọng số kênh mask khác 0; những checkpoint còn lại chưa có trọng số kênh mask học được; checkpoint vẫn chọn bằng validation.\n\n"
    text += "Đầu vào: RGB + mask tiền cảnh ước lượng từ GrabCut. Đây không phải mô hình phân đoạn tổn thương đã được huấn luyện bằng mask bệnh chuẩn. Không báo Dice/IoU bệnh khi thiếu nhãn. 5.689 ảnh gốc giữ nguyên, train/val/test 3.984/863/842; 145 mask cần fallback, ảnh vẫn được giữ. Không thêm ảnh nguồn hoặc gộp D1–D4.\n\n"
    text += frame.to_markdown(index=False) if __import__('importlib').util.find_spec('tabulate') else frame.to_csv(index=False)
    text = text.replace("# Huấn luyện 20 CNN và phân tích điểm ảnh · 25/11/2026\n\n", "# Kết quả trình bày chính · 25/11/2026\n\n**D3 chính thức dùng DINOv2 tăng cường: 116/117 = 99,15%; Macro-F1 98,75%.** Giữ nguyên bộ D3, thay mô hình suy luận. Xem bảng chính trong `KẾT QUẢ CHÍNH D1 D2 D3 D4.csv`.\n\n## Phụ lục 20 CNN để so sánh\n\n")
    text += "\n\nD3 chính thức trong demo và phần trình bày dùng DINOv2 tăng cường. Test nghiên cứu đã dùng lại; chưa bảo đảm độ đúng cho nguồn ngoài hoặc xác thực tác nhân bệnh.\n\n"
    text += "Tệp kết quả: `experiments/huan_luyen_diem_anh_2026-11-25/KẾT QUẢ 20 MÔ HÌNH VÀ ĐIỂM ẢNH.html`; biên bản: `KIỂM CHỨNG 20 MÔ HÌNH.json`; điểm từng ảnh ở `<bộ>/<mô hình>/test_predictions.csv`. Mask nằm ở `data/pixel_regions_v1`; nguồn và kiểm tra ở `reports/pixel_regions_2026-11-25`.\n\n"
    text += "Dùng PyCharm hoặc `MỞ WEBSITE ĐỒ ÁN.cmd`. Tải ảnh → 03 · Phân tích điểm ảnh → chỉnh khung → Tách nền ảnh tôm → kiểm tra ảnh → Phân tích vùng điểm ảnh. Vùng sáng/đỏ/tối là số đo màu, không phải phần trăm mắc bệnh. Có tải JSON và mask PNG. Tab Hiệu năng có báo cáo và tiến trình.\n"
    (ROOT / "docs/HUẤN LUYỆN 20 CNN VÀ ĐIỂM ẢNH 25-11-2026.md").write_text(text, encoding="utf-8")
    (RUN / "tom_tat_hoan_tat.json").write_text(json.dumps({"completed": 20, "verified": 20, "actual_epochs": epochs,
        "selected_checkpoints_with_learned_mask": learned, "cnn_selection_by_validation": selections,
        "primary_demo_results": primary,
        "new_source_images": 0, "test_reused": True, "lesion_masks": 0, "lesion_iou": None, "lesion_dice": None,
        "report_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(target, flush=True)


if __name__ == "__main__":
    main()
