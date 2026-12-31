"""Shared reference topics for both shrimp species, separate from ML labels."""
import unicodedata

from .action_guidance import MEDICINE_RULE

TOPICS = ("Tất cả", "Đốm trắng", "Đỏ thân", "Gan tụy", "Mang và vỏ", "Đường ruột", "Cơ và tăng trưởng", "Ấu trùng")
TOPIC_CODES = {
    "Đốm trắng": {"WSSV"}, "Đỏ thân": {"RED_BODY"},
    "Gan tụy": {"AHPND", "EHP", "NHP", "MBV", "HPV", "BMN"},
    "Mang và vỏ": {"BG", "FOULING", "VIBRIO", "WSSV", "TSV"},
    "Đường ruột": {"WFS", "VIBRIO", "AHPND", "BMN", "MBV"},
    "Cơ và tăng trưởng": {"IMNV", "IHHNV", "EHP", "HPV", "MBV", "RMS"},
    "Ấu trùng": {"BMN", "MBV", "VIBRIO"},
}
TOPIC_CODES["Mang và vỏ"].update({"SOFT","EROSION","FUS"})
TOPIC_CODES["Ấu trùng"].update({"LUM","TPD"})
TOPIC_CODES["Gan tụy"].add("TPD")
TOPIC_CODES["Đường ruột"].add("TPD")
TOPIC_CODES["Cơ và tăng trưởng"].add("VCMD")
RED_BODY = {
    "code": "RED_BODY", "name": "Dấu hiệu đỏ thân / đỏ đuôi", "group": "Nhóm dấu hiệu",
    "watch": "Quan sát màu đỏ/hồng ở thân, đuôi và chân; đối chiếu ánh sáng ảnh, sức ăn và số chết. Màu đỏ không xác định được một tác nhân duy nhất.",
    "source": "WOAH · WSSV: biến đổi màu đỏ/hồng không đặc hiệu",
    "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.09_WSSV.pdf",
    "candidate_label": False, "label": None,
}
TIGER_HEPATOPANCREAS = [
    {
        "code": "AHPND", "name": "Hoại tử gan tụy cấp (AHPND)", "group": "Vi khuẩn / độc tố", "label": None,
        "watch": "Gan tụy có thể nhạt màu/teo, ruột ít hoặc không có thức ăn, giảm ăn và chết bất thường; cần mô bệnh học và xét nghiệm phù hợp.",
        "source": "WOAH · Sổ tay xét nghiệm thủy sản, AHPND",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.01_AHPND.pdf",
    },
    {
        "code": "EHP", "name": "Bệnh gan tụy do vi bào tử trùng EHP", "group": "Ký sinh trùng", "label": None,
        "watch": "Theo dõi chậm lớn và phân đàn; thường không có dấu hiệu ngoài đặc hiệu. Phân trắng không đủ để kết luận EHP.",
        "source": "WOAH · Thẻ bệnh EHP (cập nhật ghi trong tài liệu: 30/09/2024)",
        "url": "https://www.woah.org/app/uploads/2022/11/a-woah-ehp-disease-card-sept-2025.pdf",
    },
]
DETAILS = {
    "WSSV": {
        "meaning": "Đốm trắng là dấu hiệu cần phân biệt với nguyên nhân môi trường hoặc vi khuẩn; có tôm nhiễm WSSV không hiện đốm rõ.",
        "confirm": "Liên hệ phòng xét nghiệm để lấy mẫu và xét nghiệm PCR WSSV theo quy trình; không xác nhận từ màu vỏ.",
        "first_steps": "Khi nghi bệnh kèm bỏ ăn/chết tăng: dùng dụng cụ riêng, kiểm tra oxy và tránh phát tán nước ao nghi bệnh; nhờ chuyên môn xử lý sớm.",
    },
    "RED_BODY": {
        "meaning": "Đây là nhóm dấu hiệu, chưa phải tên một bệnh. WSSV và các nguyên nhân khác có thể làm thân đỏ/hồng; không tự suy ra nhiễm khuẩn từ màu đỏ.",
        "confirm": "Kiểm tra đàn, môi trường và mang/gan tụy; chuyên môn chọn xét nghiệm theo tình trạng thực tế, ví dụ WSSV hoặc kiểm tra vi khuẩn khi có căn cứ.",
        "first_steps": "Đo oxy, pH, nhiệt độ và độ mặn; kiểm tra sức ăn, thu gom tôm chết theo quy trình, liên hệ thú y khi chết tăng. Không tự chọn thuốc dựa trên màu thân.",
    },
    "AHPND": {
        "meaning": "Bệnh do chủng vi khuẩn mang yếu tố độc lực liên quan độc tố PirA/PirB, ghi nhận ở tôm sú và tôm thẻ. Không phải mọi trường hợp gan tụy nhạt hoặc teo đều là AHPND.",
        "confirm": "Cần đánh giá mô bệnh học và xét nghiệm tác nhân/yếu tố độc lực phù hợp tại phòng xét nghiệm; phát hiện Vibrio nói chung chưa xác nhận AHPND.",
        "first_steps": "Ghi ngày nuôi, sức ăn và số chết; kiểm tra nước, hạn chế thức ăn dư và lây nhiễm giữa ao. Lấy mẫu theo hướng dẫn phòng xét nghiệm khi đàn có bất thường.",
    },
    "EHP": {
        "meaning": "EHP nhiễm mô gan tụy, có thể làm tôm chậm lớn; ghi nhận ở cả hai loài. Dấu hiệu ngoài thường không đặc hiệu, phân trắng không đồng nghĩa nhiễm EHP.",
        "confirm": "Theo dõi tăng trưởng và phân cỡ; gửi mẫu làm PCR EHP hoặc kiểm tra mô theo hướng dẫn chuyên môn. Ảnh toàn thân không xác nhận EHP.",
        "first_steps": "Rà soát nguồn giống, thức ăn và an toàn sinh học; ghi tăng trưởng, sức ăn, chất lượng nước và tránh chuyển tôm/dụng cụ nghi nhiễm giữa ao.",
    },
}
ALIASES = {
    "TPD": "gan tụy gan tị gan tỵ gan tuỵ hậu ấu trùng trong suốt",
    "VIBRIO": "vibrio vi khuẩn phát sáng luminous vibriosis",
    "WFS": "phân trắng phân lỏng đường ruột white feces faeces",
    "BMN": "gan tụy gan tị gan tỵ ấu trùng tuyến ruột giữa baculoviral midgut gland necrosis",
    "MBV": "gan tụy gan tị gan tỵ còi chậm lớn monodon baculovirus",
    "HPV": "gan tụy gan tị gan tỵ chậm lớn hepatopancreatic parvovirus",
    "BG": "đen mang mang đen nâu black gill",
    "FOULING": "đóng rong bám bẩn mang nguyên sinh zoothamnium epistylis",
    "RMS": "chết rải rác chết kéo dài running mortality",
    "WSSV": "đốm trắng đóm trắng white spot",
    "RED_BODY": "đỏ thân đỏ đuôi đỏ chân red body red tail",
    "AHPND": "gan tụy gan tị gan tỵ gan tuỵ hoại tử gan tụy cấp EMS chết sớm hepatopancreas",
    "EHP": "gan tụy gan tị gan tỵ gan tuỵ vi bào tử trùng chậm lớn phân đàn hepatopancreas",
    "NHP": "gan tụy gan tị gan tuỵ hepatopancreas",
}


def normalized(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold().replace("đ", "d")) if unicodedata.category(c) != "Mn").strip()


def matches_record(record: dict, query: str = "", group: str = "Tất cả", topic: str = "Tất cả") -> bool:
    if group != "Tất cả" and group != record["group"]:
        return False
    if topic != "Tất cả" and record["code"] not in TOPIC_CODES.get(topic, set()):
        return False
    haystack = " ".join(str(record.get(key, "")) for key in ("code", "name", "group")) + " " + ALIASES.get(record["code"], "")
    return normalized(query) in normalized(haystack)


def render_disease_details(code: str) -> None:
    """Render education only; never add probabilities for untrained conditions."""
    import streamlit as st
    detail = DETAILS.get(code)
    if detail is None:
        return
    st.write("**Cách hiểu:** " + detail["meaning"])
    with st.expander("Hướng xác minh và xử lý ban đầu"):
        st.write("**Xác minh:** " + detail["confirm"])
        st.write("**Việc cần làm:** " + detail["first_steps"])
        st.write("**Thuốc:** " + MEDICINE_RULE)
        st.caption("Thông tin tra cứu, chưa phải kết quả chẩn đoán hoặc phác đồ cho ao của bạn.")
