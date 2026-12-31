"""Build a readable, evidence-linked report from completed real inference runs."""
from pathlib import Path
import html
import json
import csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/thu_anh_internet_2026-11-29'
rows = json.loads((OUT / 'results.json').read_text(encoding='utf8'))
sources = json.loads((OUT / 'sources.json').read_text(encoding='utf8'))
audits = json.loads((OUT / 'overlap_audit.json').read_text(encoding='utf8'))
checks = json.loads((ROOT / 'reports/kiem_thu_toan_bo_2026-11-29/latest_batch.json').read_text(encoding='utf8'))
assert len(rows) == 96 and len({(r['dataset'], r['model']) for r in rows}) == 24
assert len(checks) == 18 and all(r['passed'] and r['exit_code'] == 0 for r in checks)
e = lambda value: html.escape(str(value), quote=True)
datasets = {'shrimp_disease_image_bd': 'D1 · Ảnh bệnh tôm BD', 'tiger_shrimp_bd': 'D2 · Tôm sú', 'shrimp_web_curated': 'D3 · Ảnh tôm nguồn web', 'whiteleg_external': 'D4 · Tôm thẻ, nguồn cộng đồng'}
labels = {'Healthy': 'Nhãn khỏe', 'Black Gill': 'Đen mang', 'Yellow Head': 'Đầu vàng', 'White Spot': 'Đốm trắng', 'D4_Healthy': 'Nhãn khỏe D4', 'D4_HEALTHY': 'Nhãn khỏe D4', 'D4_IMNV': 'IMNV', 'D4_TSV': 'TSV', 'D4_WSSV': 'WSSV'}
def table(headers, records):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+e(h)+'</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in record)+'</tr>' for record in records) + '</tbody></table></div>'

parts = ['''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Báo cáo thử mô hình với ảnh Internet</title><style>body{font:17px/1.6 system-ui;background:#09202b;color:#e8f4f5;margin:auto;padding:28px;max-width:1250px}h1,h2{color:#68e0cb}a{color:#9ecfff}table{border-collapse:collapse;width:100%;font-size:15px}td,th{border:1px solid #345260;padding:9px;text-align:left}th{background:#183b48}.scroll{overflow:auto}.note{background:#3e3420;padding:18px;border-radius:12px}section{margin:28px 0;padding:18px;border:1px solid #345260;border-radius:12px}img{max-width:100%;max-height:330px;object-fit:contain}small{color:#b4c5ca}</style><h1>Kiểm thử mô hình nhận diện bệnh tôm</h1><p>Ngày thực hiện: 29/11/2026. Mọi ảnh, log, bảng điểm và thử nghiệm nằm trên ổ D.</p><p><b>18/18 kiểm tra tự động qua; 24 checkpoint hoạt động; 96 lần dự đoán thực.</b> Kiểm tra phần mềm qua không đồng nghĩa mô hình nhận diện đúng mọi ảnh.</p><div class="note"><b>Kết luận:</b> Chưa có cơ sở chọn mô hình nhận diện ảnh Internet chính xác nhất. Ảnh người dùng báo đầu vàng và ảnh IMNV chưa được nhận diện khớp nhãn tham chiếu. Ảnh Taura gần trùng train; ảnh CFIA chứa cả tôm bệnh và đối chứng khỏe. Không tính accuracy tổng hợp từ bốn ca này.</div><h2>Phạm vi và cách đánh giá</h2><p>Đã chạy 5 kiến trúc CNN trên từng bộ D1–D4 riêng biệt (20 checkpoint), cộng 4 DINOv2. Trên trình duyệt đã thử 5 CNN và DINOv2 cho cả Tôm sú và Tôm thẻ (12 lựa chọn). Các bộ D1/D3 là phạm vi nghiên cứu, được kiểm tra bằng suy luận trực tiếp, không đưa thành lựa chọn loài giả.</p><p>Giữ nguyên checkpoint và thứ tự nhãn. Điểm trong bảng là điểm mô hình, không phải xác suất bệnh đã xác nhận. Nhãn ảnh Internet lấy theo chú thích nguồn; nhãn ảnh người dùng chưa có xét nghiệm cung cấp. Không dùng ảnh thử để huấn luyện hoặc chọn checkpoint trong đợt này.</p><h2>Ảnh tham chiếu và dự đoán phù hợp phạm vi</h2>''']
for source in sources:
    sid = source['id']
    relevant = 'tiger_shrimp_bd' if source['species'] == 'tiger' else 'whiteleg_external'
    image_path = '../kiem_tra_dau_vang_2026-11-29/anh_nguoi_dung.png' if sid == 'user_reported_yellow_head' else source['file']
    notice = ('Ảnh ghép tôm bệnh bên trái và đối chứng khỏe bên phải; không có một nhãn bệnh duy nhất cho toàn ảnh.' if source.get('mixed') else 'Ảnh người dùng báo đầu vàng; chưa có xác nhận xét nghiệm cung cấp.' if sid == 'user_reported_yellow_head' else 'Nhãn theo chú thích nguồn, chưa phải ca xét nghiệm độc lập trong đồ án.')
    audit = next(x for x in audits if x['dataset'] == relevant and x['image'] == sid)
    notice += f" Khoảng cách pHash nhỏ nhất với train {datasets[relevant]}: {audit['minimum_train_phash_distance']}."
    if audit['near_training_image']:
        notice += ' PHÁT HIỆN GẦN TRÙNG (ngưỡng ≤6): loại khỏi đánh giá ảnh mới.'
    else:
        notice += ' Không phát hiện gần trùng ở ngưỡng ≤6; điều này không chứng minh độc lập nguồn.'
    source_link = '<a href="'+e(source['source'])+'">Mở tài liệu nguồn</a>' if source.get('source') else 'Ảnh do người dùng cung cấp.'
    parts.append('<section><h3>'+e(sid)+' · Nhãn tham chiếu: '+e(labels.get(source['expected'], source['expected']))+'</h3><img alt="Ảnh thử '+e(sid)+'" src="'+e(image_path)+'"><p>'+e(notice)+'</p><p>'+source_link+'</p>')
    parts.append(table(['Mô hình', 'Nhãn dự đoán', 'Điểm (%)', 'Khớp nhãn tham chiếu'], [(r['model'], labels.get(r['prediction'], r['prediction']), f"{100*r['confidence']:.2f}", 'Có' if r['matches_source_label'] else 'Không') for r in rows if r['image'] == sid and r['dataset'] == relevant]))
    parts.append('</section>')

history_path = ROOT / 'experiments/d2_giam_nham_dau_vang_2026-11-29/tiger_shrimp_bd/vgg16_bn/history.csv'
with history_path.open(encoding='utf-8-sig', newline='') as f:
    history = list(csv.DictReader(f))
parts.append('<h2>Đợt tinh chỉnh D2 đã hoàn tất</h2><p>VGG16-BN được thử tăng cường crop ngữ cảnh trên train, giữ ảnh và mask thẳng hàng. Validation/test không thay đổi. Dừng sớm sau ba epoch; checkpoint trước tinh chỉnh (epoch 0) vẫn tốt nhất theo Macro-F1 validation. Vì vậy không thay mô hình demo. Accuracy test checkpoint được giữ là 491/524 = 93,70%; riêng recall đầu vàng là 112/126 = 88,89%. Các con số này không bảo đảm nhãn của ảnh đang tải lên.</p>')
parts.append(table(['Epoch', 'Macro-F1 validation (%)', 'Được chọn'], [(r['epoch'], f"{100*float(r['val_macro_f1']):.4f}", r['selected']) for r in history]))
parts.append('<h2>Kiểm tra tự động</h2><p>Đã cập nhật các kiểm tra giao diện cũ theo hai phạm vi loài và tab tải lười; kiểm tra mô hình dùng đúng release hiện hành, D3 dùng override tăng cường. Kiểm tra nhật ký chạy với thư mục tạm riêng, không xóa hồ sơ người dùng.</p>')
parts.append(table(['Kiểm tra', 'Kết quả', 'Thời gian (giây)'], [(r['test'], 'QUA', r['seconds']) for r in checks]))
parts.append('<h2>Toàn bộ 96 lần dự đoán</h2><p>Các dòng ngoài hệ nhãn được đánh dấu, không chấm là sai hoặc đúng cho bệnh mô hình chưa học. Không gộp kết quả khác hệ nhãn thành độ chính xác chung.</p>')
parts.append(table(['Bộ', 'Mô hình', 'Ảnh', 'Dự đoán', 'Điểm (%)', 'Có nhãn tham chiếu trong bộ'], [(datasets[r['dataset']], r['model'], r['image'], labels.get(r['prediction'], r['prediction']), f"{100*r['confidence']:.2f}", 'Có' if r['expected_label_supported'] else 'Không') for r in rows]))
parts.append('''<h2>Tệp bằng chứng và hướng tiếp tục</h2><ul><li><a href="results.json">Dự đoán đầy đủ và phân bố điểm</a></li><li><a href="sources.json">Nguồn ảnh, SHA-256 và mục đích sử dụng</a></li><li><a href="overlap_audit.json">Kiểm tra gần trùng từng bộ train</a></li><li><a href="../kiem_thu_toan_bo_2026-11-29/latest_batch.json">18 kết quả kiểm tra và đường dẫn log</a></li><li><a href="../../experiments/d2_giam_nham_dau_vang_2026-11-29/context_crop_protocol.json">Thiết kế tinh chỉnh D2</a></li></ul><p>Để cải thiện thực tế: bổ sung ảnh có nhãn xác minh cho các ca nhầm đầu vàng/đen mang và IMNV/WSSV; chia tập theo nguồn/ao/cá thể trước khi tăng cường; xây tập đánh giá ngoài nguồn đủ lớn và giữ kín khi chọn mô hình. Chọn checkpoint theo validation, báo cáo confusion matrix và recall từng bệnh; không chọn theo phần trăm hiển thị cao hơn trên một ảnh.</p><p><small>Ảnh NACA: AGDAFF–NACA 2007, D.V. Lightner; ảnh CFIA: xem tài liệu nguồn. Chỉ lưu phục vụ đối chiếu học thuật, không đưa vào train trong phép thử này. Đây là phép thử nhỏ tìm lỗi, không phải xác nhận chẩn đoán thú y.</small></p></html>''')
(OUT / 'BÁO CÁO THỬ MÔ HÌNH.html').write_text(''.join(parts), encoding='utf8')
(OUT / 'browser_checks.json').write_text(json.dumps({'date': '2026-11-29', 'url': 'http://127.0.0.1:8501/', 'cnn_comparison': [{'dataset': 'tiger_shrimp_bd', 'image': 'yhv_cfia', 'models': 5, 'csv': '../demo_exports/so_sanh_mo_hinh_20261129_202644_99769195.csv'}, {'dataset': 'whiteleg_external', 'image': 'tsv_naca', 'models': 5, 'csv': '../demo_exports/so_sanh_mo_hinh_20261129_202719_03a396ee.csv'}], 'manual_dinov2': [{'dataset': 'tiger_shrimp_bd', 'image': 'yhv_cfia', 'prediction': 'Healthy', 'displayed_percent': 58.35}, {'dataset': 'whiteleg_external', 'image': 'imnv_naca', 'prediction': 'D4_TSV', 'displayed_percent': 42.13}], 'autosave_history_for_manual_tests': False}, ensure_ascii=False, indent=2), encoding='utf8')
print('Report written; 18 checks passed; 24 checkpoints; 96 predictions. Known classification failures retained.')
