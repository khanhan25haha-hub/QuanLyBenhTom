"""Vietnamese labels and cautious, source-specific explanations for the demo."""

DATASETS = {
    "shrimp_disease_image_bd": {
        "title": "Lưu trữ · ShrimpDiseaseImageBD",
        "species": "Loài tôm chưa được xác nhận theo từng ảnh",
        "classes": "Khỏe, đen mang, đốm trắng, đen mang kèm đốm trắng",
        "about": "ShrimpDiseaseImageBD: ảnh tôm nuôi tại Bangladesh; nhãn nguồn được rà soát với hỗ trợ chuyên gia.",
    },
    "tiger_shrimp_bd": {
        "title": "D1 · Tôm sú — TigerShrimpBD",
        "species": "Tôm sú (Penaeus monodon), theo mô tả bộ dữ liệu",
        "classes": "Khỏe, đen mang, đốm trắng, đầu vàng",
        "about": "TigerShrimpBD: dữ liệu tôm sú gồm bốn nhóm trạng thái trong bộ nghiên cứu.",
    },
    "shrimp_web_curated": {
        "title": "D3 · Dấu hiệu đốm trắng — Merged Prawn and WSSV",
        "species": "Chưa xác định loài theo từng ảnh",
        "classes": "Có hoặc không có chú thích vùng đốm trắng",
        "about": "Ảnh từ nguồn cộng đồng; nhãn ghi dấu hiệu trên ảnh, chưa xác nhận WSSV bằng xét nghiệm.",
    },
    "whiteleg_external": {
        "title": "D2 · Tôm thẻ — Deteksi Penyakit Udang Vanname (v5)",
        "species": "Nguồn ghi tôm thẻ; chưa xác minh loài và bệnh theo từng ảnh",
        "classes": "Nhãn nguồn: khỏe, IMNV, TSV và WSSV",
        "about": "Nguồn Roboflow v5, xử lý riêng theo bộ. Chỉ dùng nguồn một nhãn, loại các trường hợp nhiều nhãn và gần trùng đã phát hiện với bộ cũ. Kết quả là nhận diện nhãn cộng đồng, chưa là chẩn đoán bệnh được xét nghiệm.",
    },
}

LABELS = {
    "D4_Healthy": ("Chưa thấy dấu hiệu bệnh", "Nhãn cộng đồng trong D2; không xác nhận tôm khỏe hoặc loại trừ bệnh."),
    "D4_IMNV": ("Nghi bệnh hoại tử cơ truyền nhiễm (IMNV)", "Nhãn cộng đồng nghi hoại tử cơ truyền nhiễm, chưa xác nhận tác nhân IMNV hoặc loài theo từng ảnh."),
    "D4_TSV": ("Nghi bệnh Taura (TSV)", "Nhãn cộng đồng nghi hội chứng Taura, chưa xác nhận tác nhân TSV hoặc loài theo từng ảnh."),
    "D4_WSSV": ("Nghi bệnh đốm trắng (WSSV)", "Nhãn cộng đồng nghi đốm trắng, chưa xác nhận tác nhân WSSV hoặc loài theo từng ảnh."),
    "Healthy": ("Chưa thấy dấu hiệu bệnh", "Mô hình xếp ảnh gần nhóm được gán nhãn khỏe trong các lớp đã học. Kết quả không loại trừ bệnh khác hoặc nhiễm bệnh chưa biểu hiện."),
    "BG": ("Dấu hiệu đen mang", "Đen mang là tình trạng mang đổi màu. Màu sẫm có thể liên quan nhiều nguyên nhân; ảnh và điểm mô hình không xác định được tác nhân."),
    "Black Gill": ("Dấu hiệu đen mang", "Đen mang là tình trạng mang đổi màu. Màu sẫm có thể liên quan nhiều nguyên nhân; ảnh và điểm mô hình không xác định được tác nhân."),
    "WSSV": ("Nghi dấu hiệu bệnh đốm trắng (WSSV)", "Lớp nguồn mang tên WSSV. Đốm trắng trên vỏ là một dấu hiệu có thể gặp, nhưng cần xét nghiệm để xác nhận tác nhân; không phải ảnh nào cũng thể hiện dấu hiệu rõ."),
    "BG_WSSV": ("Nghi đen mang kèm đốm trắng", "Lớp nguồn gán kết hợp đen mang và WSSV. Dự đoán gần lớp này không tự xác nhận đồng nhiễm hoặc xác định nguyên nhân."),
    "Yellow Head": ("Nghi dấu hiệu bệnh đầu vàng", "Lớp nguồn gán nhãn đầu vàng. Màu sắc trên ảnh có thể bị ảnh hưởng bởi ánh sáng và tình trạng mẫu; cần kiểm tra chuyên môn để xác nhận."),
    "No_White_Spot_Annotated": ("Không có vùng đốm trắng được chú thích", "Nguồn D3 không đánh dấu vùng đốm trắng trong nhóm này. Đây không phải bằng chứng tôm khỏe hoặc không mang bệnh."),
    "White_Spot_Annotated": ("Có dấu hiệu đốm trắng được chú thích", "Mô hình xếp ảnh gần nhóm có chú thích đốm trắng trong D3. Nhãn này chưa được xác nhận là WSSV bằng xét nghiệm."),
}

# Visual checks are prompts for human review, not observations made by the model.
VISUAL_CHECKS = {
    "D4_Healthy": "Đối chiếu toàn thân, mang, sức ăn và diễn biến đàn; nhãn nguồn không chứng minh khỏe.",
    "D4_IMNV": "Đối chiếu cơ bụng/đuôi đục trắng trên ảnh gốc; cần phân biệt stress, thiếu oxy và nguyên nhân khác, xét nghiệm khi nghi IMNV.",
    "D4_TSV": "Đối chiếu đỏ thân/đuôi, vỏ và diễn biến đàn; màu đỏ không đặc hiệu cho TSV, cần chuyên môn và xét nghiệm.",
    "D4_WSSV": "Quan sát vỏ và diễn biến đàn; đốm trắng không xác nhận virus, cần xét nghiệm WSSV khi có căn cứ.",
    "Healthy": "Đối chiếu toàn bộ thân, mang và vỏ trên ảnh gốc; ảnh đơn lẻ không thể xác nhận tôm khỏe.",
    "BG": "Quan sát mang gần vùng đầu trên ảnh gốc xem có đổi màu sẫm rõ hay không.",
    "Black Gill": "Quan sát mang gần vùng đầu trên ảnh gốc xem có đổi màu sẫm rõ hay không.",
    "WSSV": "Quan sát vỏ tôm trên ảnh gốc xem có các đốm trắng rõ hay không; ảnh không xác nhận virus WSSV.",
    "BG_WSSV": "Quan sát riêng mang gần đầu và các đốm trắng trên vỏ; cần cả hai dấu hiệu để đối chiếu nhãn kết hợp.",
    "Yellow Head": "Quan sát màu vùng đầu trên ảnh gốc và kiểm tra ảnh có bị ám màu do ánh sáng hay không.",
    "No_White_Spot_Annotated": "Kiểm tra vỏ tôm trên ảnh gốc; nhãn chỉ nói nguồn không chú thích vùng đốm trắng.",
    "White_Spot_Annotated": "Quan sát vỏ tôm trên ảnh gốc xem có vùng sáng dạng đốm rõ hay không; nhãn không xác nhận tác nhân bệnh.",
}

MODEL_NAMES = {
    "resnet18": "ResNet18 · Mạng dư gọn",
    "mobilenet_v3_small": "MobileNetV3-Small · Mạng nhẹ",
    "efficientnet_b0": "EfficientNet-B0 · Cân bằng hiệu quả",
    "densenet121": "DenseNet121 · Kết nối đặc",
    "vgg16_bn": "VGG16-BN · Mạng tích chập sâu",
    "dinov2_linear_probe": "DINOv2 · Đặc trưng ảnh và đầu phân loại",
}


def label_name(name: str) -> str:
    return LABELS.get(name, (name, "Chưa có mô tả cho nhãn này."))[0]
