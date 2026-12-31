"""Persist source/data-access findings without inventing new trained labels."""
from pathlib import Path
import html
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime

sources=[
 dict(name='Caratani · Shrimp Disease AI',url='https://universe.roboflow.com/caratani/shrimp-disease-ai',
      labels=['AHPND','BGD','BSD','CMD','EHP','IHHNV','IMNV','TSV','WFD','WSSV','YHD'],
      evidence='Trang dự án công bố 87 ảnh nguồn, CC BY 4.0; bản v2 có 186 ảnh sau tăng cường.',
      decision='Ứng viên; chưa tải được ZIP hợp lệ để kiểm tra từng ảnh/nhãn/loài và trùng ảnh. Chưa đưa vào train.',
      data_access='Chưa có ZIP hợp lệ trong dự án; trang export còn ở bước kiểm tra bảo mật khi mở bằng trình duyệt ngày 30/11/2026',eligible_for_training=False),
 dict(name='Centex Shrimp / Mahidol · 1.357 vi ảnh gan tụy',url='https://www.mdpi.com/2076-2615/15/21/3194#sec8-animals-15-03194',
      labels=['AHPND','EHP','HPV','Normal'],evidence='Mục Data Availability ghi dữ liệu không công khai do hạn chế sở hữu, liên hệ tác giả để xin quyền.',
      decision='Tài liệu có thật; không có bộ ảnh để train. Nếu được cấp dữ liệu, phải dùng nhánh mô học riêng.',
      data_access='Không công khai',eligible_for_training=False),
 dict(name='Scientific Reports · ERCN',url='https://www.nature.com/articles/s41598-025-94413-3#data-availability',
      labels=[],evidence='Mục Data availability yêu cầu xin dữ liệu từ tác giả; không có đường dẫn ZIP công khai trong mục này.',
      decision='Chưa có dữ liệu được cấp; không lấy chỉ số của bài báo làm kết quả của đồ án.',
      data_access='Cần tác giả cung cấp',eligible_for_training=False),
 dict(name='MMSD25 / ShrimpFusionNet',url='https://huggingface.co/ducdatit2002/ShrimpFusionNet/tree/main',
      labels=['Healthy','WSSV','AHPND','EHP','Bacterial necrosis'],
      evidence='Trang Files có cổng kiểm soát truy cập. README phân biệt tập con minh họa và bộ đầy đủ không công khai.',
      decision='Chưa có quyền và tệp ảnh hợp lệ; không coi tập con là benchmark đầy đủ hoặc tự nhận 3.625 ảnh đã tải.',
      data_access='Kiểm soát truy cập và điều kiện sử dụng',eligible_for_training=False),
 dict(name='Mendeley WFS · Guangdong Ocean University',url='https://data.mendeley.com/datasets/kbv6mk2c5h/1',
      labels=['WFS','CON'],evidence='Đã đọc metadata cả 3 thư mục: 32 FASTQ.gz, 2 md5.txt và 2 XLSX; không có JPG/PNG trong danh sách 36 tệp.',
      decision='Nguồn nghiên cứu WFS có thật nhưng là dữ liệu giải trình tự/chỉ số nước, không phải tập ảnh bệnh.',
      data_access='Công khai; sai loại dữ liệu cho mô hình ảnh',eligible_for_training=False),
 dict(name='Intelligent System for Monitoring Shrimp Farming Ponds',url='https://www.mdpi.com/2076-3417/16/16/8300',
      labels=['foam','floater','shrimp'],evidence='Bài gốc nêu 4.508 ảnh cho ba lớp bọt, vật nổi và tôm; dẫn Zenodo 10.5281/zenodo.20819015.',
      decision='Không phải nhãn bệnh; không gán foam/floater thành bệnh hoặc dùng số liệu này để mở rộng bảng dự đoán bệnh.',
      data_access='Có dẫn dữ liệu công khai; nhãn không phù hợp',eligible_for_training=False),
 dict(name='Hugging Face · leminhhung0101/shrimp_diseaseClassification',url='https://huggingface.co/datasets/leminhhung0101/shrimp_diseaseClassification',
      labels=['blackgill','healthy','whitespot'],evidence='ZIP đã tải và kiểm tra trước đó: 1.957 dòng chú thích / 1.652 ảnh duy nhất. Metadata chưa nêu đủ loài và giấy phép ảnh.',
      decision='Giữ ở vùng ứng viên; không tự xác nhận loài, quyền sử dụng hoặc thêm AHPND/EHP từ bộ chỉ có ba nhãn này.',
      data_access='Đã có ZIP, chưa đủ hồ sơ để chấp nhận train',eligible_for_training=False),
]
payload=dict(reviewed_on='2026-11-30',sources=sources,new_disease_classes_trained=0,
             eligible_new_sources=0,existing_d4_preserved=True,d1_d2_d3_unchanged=True,
             policy='Chỉ ghi đã huấn luyện khi có ảnh, nhãn, nguồn, quyền sử dụng, chia nhóm chống trùng và kết quả chạy thật. Nguồn bài báo không tự biến thành dữ liệu ảnh.')
(ROOT/'config/d4_source_review.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
out=ROOT/'reports/kiem_toan_tai_lieu_2026-11-30'
e=html.escape
body=''.join('<tr><td><a href="'+e(r['url'],quote=True)+'">'+e(r['name'])+'</a></td><td>'+e(', '.join(r['labels']) or 'Xem bài gốc')+'</td><td>'+e(r['evidence'])+'</td><td>'+e(r['decision'])+'</td></tr>' for r in sources)
(out/'RÀ SOÁT DỮ LIỆU MỞ RỘNG D4.html').write_text('<!doctype html><meta charset="utf-8"><title>Nguồn mở rộng D4</title><style>body{font:16px system-ui;color:#13343e;margin:30px}table{border-collapse:collapse}th,td{border:1px solid #bdced3;padding:12px;vertical-align:top}a{color:#066879}</style><h1>Rà soát dữ liệu mở rộng D4 · 30/11/2026</h1><p>'+e(payload['policy'])+'</p><p>7 nguồn được rà. Chưa có nguồn mới đủ điều kiện train trong đợt rà này; số lớp bệnh huấn luyện thêm: 0. Giữ nguyên D1–D4 hiện có. Chưa có mức chính xác mới để báo cáo.</p><table><tr><th>Nguồn thật</th><th>Nhãn / nội dung</th><th>Minh chứng đã đọc</th><th>Quyết định</th></tr>'+body+'</table>',encoding='utf8')
print('Saved review of 7 D4 candidates; 0 new trained labels. Original datasets/checkpoints unchanged.')
