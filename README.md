# Hệ thống hỗ trợ nhận diện bệnh trên tôm sú và tôm thẻ chân trắng

Ứng dụng Streamlit phân tích ảnh tôm, dự đoán loài và hiển thị dấu hiệu nghi ngờ theo từng ảnh. Kết quả dùng để sàng lọc, không xác nhận tác nhân gây bệnh.

## Chạy bản nộp trên Windows

Giải nén toàn bộ gói Nop_DA2_233319.zip được gửi riêng vào thư mục ngắn có quyền ghi. Bấm đúp **MỞ WEBSITE ĐỒ ÁN.cmd** và giữ cửa sổ lệnh mở khi dùng Chrome. Nhấn Ctrl+C để dừng.

GitHub chứa mã nguồn. Chức năng dự đoán cần các tệp trọng số, dữ liệu và môi trường đi kèm trong gói nộp. Tải Source code (zip) từ GitHub sẽ không có các tệp này.

## Thực nghiệm

Ba bộ được sử dụng riêng. Mỗi bộ có năm cấu hình gồm ResNet18, EfficientNet-B0, DenseNet121, VGG16-BN và DINOv2 với đầu phân loại.

| Bộ | Nội dung | Train | Validation | Test |
|---|---|---:|---:|---:|
| D1 | TigerShrimpBD | 2493 | 540 | 524 |
| D2 | Tôm thẻ, bản đã rà soát | 140 | 31 | 30 |
| D3 | Ảnh chú thích đốm trắng | 551 | 121 | 117 |

## Đọc mã và kiểm tra

Trong thư mục **Đồ án nhận diện bệnh tôm**, xem **app.py** cho giao diện, **shrimp_ml** cho xử lý ảnh và suy luận, **config/study_protocol.json** cho danh sách 15 cấu hình và **scripts** cho các công cụ nghiên cứu. Một số script lưu lại các lần thử trước. Dùng giao thức 3 × 5 để đối chiếu kết quả chính thức.

Trong bản nộp đầy đủ, chạy **CHẠY 17 KIỂM THỬ.cmd**. Tệp **KiemThu/verify_cpu_671.py** đối chiếu điểm EfficientNet-B0 với CSV gốc. Tỷ lệ tái lập điểm không đo độ chính xác chẩn đoán trên ảnh mới.
