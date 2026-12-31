"""Generate an evidence-linked Vietnamese report for the D3 update."""
import base64
import hashlib
import html
import json
from pathlib import Path, PureWindowsPath
import shutil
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

RUN = ROOT / "experiments/d3_tang_cuong_2026-11-25"
DATASET = "shrimp_web_curated"
NAMES = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0",
         "densenet121": "DenseNet121", "vgg16_bn": "VGG16-BN", "dinov2_linear_probe": "DINOv2"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def embed(path):
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    report = read(RUN / DATASET / "report.json")
    evidence = read(RUN / "kiem_chung_doc_lap_ma_suy_luan.json")
    assert evidence["passed"] and evidence["inference_batch_size"] == 1
    ui = read(RUN / "kiem_tra_demo_thuc_te.json")
    assert ui["passed"]
    classes = report["class_names"]
    rows = []
    for run_id, stage in [("huan_luyen_2026-11-24", "CNN tinh chỉnh"), ("d3_dac_trung_co_dinh_2026-11-24", "CNN đặc trưng cố định")]:
        for model, name in NAMES.items():
            path = ROOT / "experiments" / run_id / DATASET / model / "test_report.json"
            if not path.exists():
                continue
            item = read(path)
            rows.append({"Giai đoạn": stage, "Mô hình": name, "Đúng": item["correct_predictions"],
                         "Số ảnh": item["test_samples"], "Accuracy": item["accuracy"], "Macro-F1": item["macro_f1"]})
    previous = read(ROOT / "experiments/dinov2_2026-11-24" / DATASET / "report.json")
    for stage, item in [("DINOv2 trước tăng cường", previous), ("DINOv2 tăng cường · mặc định D3", report)]:
        rows.append({"Giai đoạn": stage, "Mô hình": "DINOv2 + hồi quy logistic", "Đúng": item["test"]["correct"],
                     "Số ảnh": item["test"]["n"], "Accuracy": item["test"]["accuracy"], "Macro-F1": item["test"]["macro_f1"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(RUN / "SO SÁNH KẾT QUẢ D3.csv", index=False, encoding="utf-8-sig")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    values = [previous["test"]["accuracy"] * 100, report["test"]["accuracy"] * 100]
    bars = axes[0].bar(["DINOv2 trước", "DINOv2 tăng cường"], values, color=["#7797a5", "#12846b"], width=.55)
    axes[0].bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=5)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Cùng 117 ảnh test D3 giữ nguyên")
    matrix = np.asarray(report["test"]["confusion_matrix"])
    axes[1].imshow(matrix, cmap="Blues")
    short_names = ["Không chú thích đốm", "Có chú thích đốm"]
    axes[1].set_xticks([0, 1], short_names, rotation=12)
    axes[1].set_yticks([0, 1], short_names)
    axes[1].set_xlabel("Nhãn dự đoán")
    axes[1].set_ylabel("Nhãn nguồn thực tế")
    axes[1].set_title("Ma trận nhầm lẫn · DINOv2 tăng cường")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > 50 else "black", fontsize=18)
    fig.suptitle("Nhãn dấu hiệu nguồn; test nghiên cứu đã dùng lại, chưa xác nhận bệnh bằng xét nghiệm", fontsize=11)
    figure = RUN / "BIỂU ĐỒ KẾT QUẢ D3.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    prediction_frame = pd.read_csv(RUN / DATASET / "test_predictions.csv")
    errors = prediction_frame[prediction_frame.true_label != prediction_frame.predicted_label]
    errors.to_csv(RUN / "ẢNH DỰ ĐOÁN SAI.csv", index=False, encoding="utf-8-sig")
    wrong = errors.iloc[0]
    wrong_path = ROOT / "data/processed" / DATASET / Path(*PureWindowsPath(wrong.path).parts[-3:])
    sources = pd.read_csv(ROOT / "reports/tim_kiem_D3_bo_sung_2026-11-25/nguon_bo_sung_va_quyet_dinh.csv")
    source_list = "".join(f'<li><a href="{html.escape(row.url, quote=True)}">{html.escape(row.source)}</a>: {html.escape(row.audit)}. <strong>{html.escape(row.decision)}</strong>.</li>' for row in sources.itertuples())
    display = frame.copy()
    for name in ["Accuracy", "Macro-F1"]:
        display[name] = display[name].map(lambda value: f"{value:.2%}")
    comparison = display.to_html(index=False, border=0, escape=True)
    val, test = report["validation"], report["test"]
    narrative = f"""# Cập nhật D3 · 25/11/2026

Thư mục chính: `D:\\Đồ Án 2\\Đồ án nhận diện bệnh tôm`.

DINOv2 tăng cường đạt **{test['correct']}/{test['n']} = {test['accuracy']:.2%}** trên tập test D3 giữ nguyên; Macro-F1 **{test['macro_f1']:.2%}**. Bản trước đạt {previous['test']['correct']}/{previous['test']['n']} = {previous['test']['accuracy']:.2%}. Validation đạt {val['correct']}/{val['n']} = {val['accuracy']:.2%}.

## Đã thực hiện

- Đã thử lại 5 CNN với encoder ImageNet cố định và đầu logistic. Kết quả thật từ 44,44% đến 78,63%; chưa đạt 80%, không đưa các bản này làm mặc định.
- Đã huấn luyện một đầu DINOv2 mới: 551 ảnh train gốc, 4 góc nhìn mỗi ảnh (gốc, lật ngang, sáng 0,9 và sáng 1,1), tổng 2.204 mẫu biến thể. Đây **không phải 2.204 ảnh nguồn mới**. Giữ encoder cố định; không báo số epoch huấn luyện CNN cho quá trình fit logistic.
- Chọn C và trọng số từ 8 cấu hình bằng StratifiedGroupKFold 5 phần trong TRAIN, nhóm ảnh/video không nằm ở cả hai phía trong mỗi fold; scaler chỉ fit trên phần train của mỗi fold. Cấu hình chọn: C=1, không trọng số nhóm. Macro-F1 ngoài fold: {report['selected']['macro_f1']:.2%} trên các biến thể train.
- Giữ nguyên validation 121 ảnh và test 117 ảnh; không gộp D1/D2/D4. SHA-256 manifest: `{report['split_manifest_sha256']}`. Đã kiểm tra lại SHA-256 và giải mã cả 789 ảnh.
- Chạy suy luận lại từng ảnh trong toàn bộ 117 ảnh test, đúng {evidence['correct']}/117; nhãn khớp toàn bộ CSV. Sai khác điểm lớn nhất giữa batch train và chạy từng ảnh: {evidence['maximum_probability_difference']:.8f}; không thay đổi nhãn hay accuracy.
- Sửa bản đồ nhiệt DINOv2 cho nhãn âm: dùng chênh lệch hai logit thay cho logit 0 hằng số. Điểm dự đoán giữ nguyên. Kiểm tra hai nhãn đều sinh được bản đồ nhiệt.
- Demo D3 mặc định dùng bản mới; D1/D2/D4 giữ mô hình chọn bằng validation. Vẫn có lựa chọn thủ công và so sánh 5 CNN.

## Giới hạn của số phần trăm

Test này đã dùng ở các đợt nghiên cứu trước và đã được xem khi duyệt bản demo. Không gọi là tập kiểm định ngoài nguồn chưa từng xem. Nhãn chỉ là “có/không được chú thích đốm trắng”, không xác nhận WSSV, không xác nhận từng loài theo ảnh. Kết quả 99,15% không phải bảo đảm 99,15% cho mọi ảnh người dùng tải lên; ứng dụng không cộng điểm hoặc ép ngưỡng tin cậy.

Ma trận nhầm lẫn (hàng nhãn nguồn, cột dự đoán; thứ tự không đốm/có đốm): `[[91, 1], [0, 25]]`. Một ảnh nguồn không được đánh dấu đốm bị dự đoán có đốm; giữ nguyên ảnh sai trong tập test và CSV. Với nhãn có đốm: precision 25/26 = 96,15%, recall 25/25 = 100% trên tập này; đây không phải độ nhạy xét nghiệm bệnh.

## Nguồn dữ liệu mới

Đã rà soát 10 nguồn và lưu quyết định ở `reports/tim_kiem_D3_bo_sung_2026-11-25/nguon_bo_sung_va_quyet_dinh.csv`. **Chưa thêm ảnh nguồn mới: 0 ảnh.** Roboflow Le Toan/Ashiq export trả HTTP 403; GitHub Ryan ghi rõ dữ liệu cắt từ D1; các nguồn khác là NLP/CSV, ảnh giao diện hoặc chưa có giấy phép/nhãn nguồn rõ. Không sử dụng ảnh cá, ảnh bệnh suy đoán hoặc biến thể D1 làm dữ liệu mới cho D3. Không có khẳng định đã được chuyên gia/xét nghiệm xác thực cho những nguồn chưa xác thực.

## Mở kết quả và chạy demo

- Báo cáo dễ đọc: `experiments/d3_tang_cuong_2026-11-25/KẾT QUẢ D3 VÀ KIỂM CHỨNG.html`.
- Checkpoint: `experiments/d3_tang_cuong_2026-11-25/shrimp_web_curated/linear_head.npz`.
- Điểm từng ảnh: `kiem_thu_lai_toan_bo_117_anh.csv`; bảng đầy đủ: `SO SÁNH KẾT QUẢ D3.csv`; ảnh sai: `ẢNH DỰ ĐOÁN SAI.csv` trong cùng thư mục.
- Kiểm chứng: `kiem_chung_doc_lap_ma_suy_luan.json` và `kiem_tra_demo_thuc_te.json`.
- Mở `D:\\Đồ Án 2\\MỞ WEBSITE ĐỒ ÁN.cmd`, hoặc Run cấu hình **Chạy đồ án nhận diện bệnh tôm** trong PyCharm. Giữ bật **Tự động chọn mô hình**, chọn **Tất cả** để D3 dùng bản mới.
- Môi trường Python 3.12.10 đã khôi phục tại `work/python312` trên D, chữ ký Python Software Foundation hợp lệ. Venv hiện dùng runtime này; thư viện và dữ liệu cũ được giữ nguyên. Nguồn: https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip . SHA-256 gói: `4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3`.
"""
    (ROOT / "docs/CẬP NHẬT D3 VÀ KIỂM CHỨNG 25-11-2026.md").write_text(narrative, encoding="utf-8")
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kết quả D3 và kiểm chứng · 25/11/2026</title>
<style>body{{margin:0;background:#09212b;color:#edf9fc;font:16px/1.65 'Segoe UI',sans-serif}}main{{max-width:1150px;margin:auto;padding:40px 24px}}h1{{font-size:34px;line-height:1.25}}h2{{margin-top:36px;color:#83e4d2}}a{{color:#9bd2ff}}.cards{{display:flex;gap:16px;flex-wrap:wrap}}.card{{padding:20px;background:#123a47;border:1px solid #35716f;border-radius:14px;flex:1;min-width:190px}}.number{{font-size:33px;color:#83e4d2;font-weight:700}}.note{{padding:18px;background:#3b331e;border-left:4px solid #eac26b;border-radius:9px}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #34616b}}th{{background:#174350}}img.chart{{width:100%;background:white;border-radius:10px}}img.example{{width:310px;max-width:100%;border-radius:10px}}code{{overflow-wrap:anywhere}}li{{margin-bottom:10px}}footer{{margin-top:36px;border-top:1px solid #34616b;padding-top:20px;color:#abc9d1}}</style>
<main><p>ĐỒ ÁN 2 · CẬP NHẬT D3 · 25/11/2026</p><h1>Kết quả huấn luyện và kiểm chứng D3</h1>
<div class="cards"><div class="card">Accuracy test<div class="number">{test['accuracy']:.2%}</div>{test['correct']}/{test['n']} ảnh đúng, 1 ảnh sai</div><div class="card">Macro-F1 test<div class="number">{test['macro_f1']:.2%}</div>DINOv2 tăng cường</div><div class="card">Ảnh nguồn mới đã thêm<div class="number">0</div>Không tính biến thể là ảnh nguồn mới</div></div>
<p class="note">Tập test nghiên cứu đã dùng lại. Nhãn có/không được chú thích đốm trắng; chưa xác nhận bệnh WSSV bằng xét nghiệm và chưa xác nhận loài từng ảnh. Không phải cam kết đúng cho mọi ảnh mới.</p>
<h2>So sánh trên cùng tập test giữ nguyên</h2><img class="chart" alt="Biểu đồ accuracy và ma trận nhầm lẫn D3" src="{embed(figure)}"><div class="table">{comparison}</div>
<p>Năm CNN dùng đặc trưng cố định chưa đạt 80%. Bảng giữ nguyên các điểm thấp. D3 mặc định dùng DINOv2 tăng cường đã duyệt; người dùng vẫn chọn thủ công được.</p>
<h2>Huấn luyện như thế nào?</h2><p>551 ảnh train gốc tạo 4 góc nhìn: gốc, lật ngang, sáng 0,9 và sáng 1,1; tổng 2.204 mẫu train. Không thêm ảnh nguồn mới, không tăng cường val/test. Giữ encoder DINOv2 cố định, fit đầu hồi quy logistic. Chọn trong 8 cấu hình bằng đánh giá chéo 5 phần theo nhóm trong train; scaler chỉ fit ở phía train của mỗi fold. Mọi biến thể của ảnh và nhóm video đi cùng nhau.</p>
<p>Cấu hình chọn: C=1, không trọng số nhóm; Macro-F1 ngoài fold {report['selected']['macro_f1']:.2%}. Validation: {val['correct']}/{val['n']} = {val['accuracy']:.2%}. D1, D2, D4 riêng biệt và không đổi dữ liệu.</p>
<h2>Ảnh dự đoán sai được giữ lại</h2><img class="example" alt="Ảnh nguồn không chú thích đốm bị mô hình dự đoán có đốm" src="{embed(wrong_path)}"><p>Nhãn nguồn: không được chú thích đốm trắng. Dự đoán: có đốm trắng. Không sửa nhãn hoặc loại ảnh này để tăng điểm. Từ ảnh này chưa thể kết luận tôm thực sự có bệnh gì.</p>
<h2>Kiểm chứng bằng mã suy luận thực tế</h2><ul><li>Chạy lại từng ảnh trong 117 ảnh test: {evidence['correct']} ảnh đúng; nhãn dự đoán khớp CSV. Sai khác điểm lớn nhất giữa các kích thước batch: {evidence['maximum_probability_difference']:.8f}, không thay đổi nhãn.</li><li>Kiểm tra SHA-256 và giải mã 789 ảnh; nhóm/SHA không trùng giữa train, validation, test. Đối chiếu lựa chọn CV và các fold.</li><li>Kiểm tra app Streamlit thật: D3 mặc định dùng đúng checkpoint, hiển thị 99,15% test; điểm của ảnh tải lên giữ đúng suy luận. Không ghi hồ sơ người dùng trong lúc test.</li><li>Sửa bản đồ nhiệt cho lớp âm của mô hình nhị phân. Đã kiểm tra hai nhãn đều tạo được vùng giải thích; màu nóng không phải bằng chứng chẩn đoán bệnh.</li></ul>
<p><strong>SHA-256 checkpoint:</strong> <code>{evidence['head_sha256']}</code></p><p><strong>SHA-256 manifest giữ nguyên:</strong> <code>{report['split_manifest_sha256']}</code></p>
<h2>Nguồn công khai đã rà soát</h2><p>Chưa có ảnh bổ sung đủ điều kiện nhập. Một số export trả 403; một số kho chứa ảnh D1, dữ liệu văn bản hoặc chưa chứng minh nguồn/nhãn ảnh.</p><ul>{source_list}</ul>
<h2>Tìm tệp ở đâu?</h2><p><code>D:\\Đồ Án 2\\Đồ án nhận diện bệnh tôm\\experiments\\d3_tang_cuong_2026-11-25</code></p><ul><li><a href="kiem_thu_lai_toan_bo_117_anh.csv">CSV kiểm thử lại từng ảnh</a></li><li><a href="SO SÁNH KẾT QUẢ D3.csv">Bảng so sánh đầy đủ</a></li><li><a href="ẢNH DỰ ĐOÁN SAI.csv">Danh sách ảnh dự đoán sai</a></li><li><a href="kiem_chung_doc_lap_ma_suy_luan.json">Biên bản kiểm chứng mã suy luận</a></li><li><a href="kiem_tra_demo_thuc_te.json">Biên bản chạy thử giao diện</a></li></ul>
<footer>Đây là báo cáo kết quả nghiên cứu theo nhãn nguồn. Kết quả mọi cấu hình đều được lưu; không nâng điểm, không gộp tập dữ liệu và không khẳng định đã được xác thực lâm sàng.</footer></main></html>"""
    target = RUN / "KẾT QUẢ D3 VÀ KIỂM CHỨNG.html"
    target.write_text(page, encoding="utf-8")
    shutil.copyfile(ROOT / "scripts/train_d3_augmented_probe.py", RUN / "ma_nguon_huan_luyen.py")
    provenance = {"training_script_sha256": hashlib.sha256((RUN / "ma_nguon_huan_luyen.py").read_bytes()).hexdigest(),
                  "verification_script_sha256": hashlib.sha256((ROOT / "scripts/verify_d3_update.py").read_bytes()).hexdigest(),
                  "demo_release": read(ROOT / "config/demo_release.json"), "report": str(target.relative_to(ROOT))}
    (RUN / "phien_ban_va_ma_kiem_tra.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(target, flush=True)


if __name__ == "__main__":
    main()
