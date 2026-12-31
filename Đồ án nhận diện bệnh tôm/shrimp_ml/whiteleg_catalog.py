"""Source-linked disease reference for whiteleg shrimp; not model output."""

from .disease_knowledge import RED_BODY
from .catalog_additions import WHITELEG_ADDITIONS

WHITELEG_DISEASES = [
    {
        "code": "WSSV", "name": "Bệnh đốm trắng", "group": "Virus",
        "watch": "Có thể có đốm trắng trên vỏ; một số con nhiễm không có đốm. Đốm trắng cũng có thể do nguyên nhân khác.",
        "source": "WOAH · Sổ tay xét nghiệm thủy sản, WSSV",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.09_WSSV.pdf",
        "candidate_label": True,
    },
    {
        "code": "TSV", "name": "Hội chứng Taura", "group": "Virus",
        "watch": "Quan sát đuôi, vỏ và diễn biến bất thường trong đàn; hình ngoài không đủ xác nhận TSV.",
        "source": "WOAH · Sổ tay xét nghiệm thủy sản, TSV",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.08_TS.pdf",
        "candidate_label": True,
    },
    {
        "code": "IMNV", "name": "Bệnh hoại tử cơ", "group": "Virus",
        "watch": "Theo dõi vùng cơ đuôi đục trắng và tôm yếu; nhiều nguyên nhân khác cũng có thể làm cơ đổi màu.",
        "source": "WOAH · Bệnh hoại tử cơ truyền nhiễm",
        "url": "https://www.woah.org/en/disease/infectious-myonecrosis/",
        "candidate_label": True,
    },
    {
        "code": "AHPND", "name": "Hoại tử gan tụy cấp", "group": "Vi khuẩn / độc tố",
        "watch": "Có thể thấy gan tụy nhạt hoặc teo, ruột ít thức ăn; cần kiểm tra mô và xét nghiệm tác nhân.",
        "source": "WOAH · Sổ tay xét nghiệm thủy sản, AHPND",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.01_AHPND.pdf",
        "candidate_label": False,
    },
    {
        "code": "EHP", "name": "Nhiễm vi bào tử trùng EHP", "group": "Ký sinh trùng",
        "watch": "Có thể chậm lớn hoặc tăng trưởng không đều; ảnh ngoài thường không cho dấu hiệu đặc hiệu.",
        "source": "WOAH · Thẻ bệnh EHP",
        "url": "https://www.woah.org/app/uploads/2022/11/a-woah-ehp-disease-card-sept-2025.pdf",
        "candidate_label": False,
    },
    {
        "code": "IHHNV", "name": "Hoại tử dưới vỏ và cơ quan tạo máu", "group": "Virus",
        "watch": "Có thể chậm lớn hoặc dị hình; ảnh đơn lẻ không phân biệt được tác nhân.",
        "source": "WOAH · Bộ luật thủy sản, IHHNV",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahc/current/chapitre_ihhn.pdf",
        "candidate_label": False,
    },
    {
        "code": "YHV1", "name": "Bệnh đầu vàng", "group": "Virus",
        "watch": "Có thể đổi màu vùng đầu; màu ánh sáng và bệnh khác có thể gây nhầm lẫn.",
        "source": "WOAH · Sổ tay xét nghiệm thủy sản, YHV1",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.10._Yellowhead_genotype1.pdf",
        "candidate_label": False,
    },
    {
        "code": "DIV1", "name": "Nhiễm virus ánh kim ở giáp xác", "group": "Virus",
        "watch": "Ảnh ngoài không có dấu hiệu riêng đủ tin cậy để xác nhận DIV1.",
        "source": "WOAH · Bộ luật thủy sản, DIV1",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahc/current/chapitre_decapod_iridescent.pdf",
        "candidate_label": False,
    },
    {
        "code": "NHP", "name": "Viêm gan tụy hoại tử", "group": "Vi khuẩn",
        "watch": "Cần kết hợp quan sát đàn, gan tụy và xét nghiệm; ảnh toàn thân không đủ xác nhận.",
        "source": "WOAH · Bộ luật thủy sản, Hepatobacter penaei",
        "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahc/current/chapitre_necrotising_hepatopancreatitis.pdf",
        "candidate_label": False,
    },
]

# A symptom reference, not a new disease label or an ML output.
WHITELEG_DISEASES.insert(1, dict(RED_BODY))
WHITELEG_DISEASES.extend(dict(row) for row in WHITELEG_ADDITIONS)

from .reference_evidence import attach_evidence
attach_evidence(WHITELEG_DISEASES, 'whiteleg')
