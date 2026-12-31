"""Source-backed, conditional care guidance; never an image-based prescription."""

import copy
import html


VERSION = "2026-11-26.1"
SOURCES = {
    "tsv": {"title": "CFIA · Taura syndrome: dấu hiệu, xét nghiệm và điều trị", "url": "https://inspection.canada.ca/en/animal-health/aquatic-animals/diseases/reportable-diseases/taura-syndrome/fact-sheet"},
    "imnv": {"title": "WOAH Aquatic Manual 2023 · Chẩn đoán nhiễm IMNV", "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.05_IMN.pdf"},
    "water": {"title": "FAO · Quản lý chất lượng nước ao tôm", "url": "https://www.fao.org/4/ac210e/AC210E09.htm"},
    "gill": {"title": "FAO · Phòng bệnh và quản lý sức khỏe tôm (1997)", "url": "https://www.fao.org/fishery/docs/CDrom/aquaculture/a0845t/volume2/docrep/field/377193.htm"},
    "wssv": {"title": "ICAR-CIBA · White spot disease advisory", "url": "https://ciba.res.in/wp-content/uploads/2020/06/White-Spot-Advisory.pdf"},
    "yhv": {"title": "CFIA · Yellow head disease fact sheet", "url": "https://inspection.canada.ca/en/animal-health/aquatic-animals/diseases/reportable-diseases/yellow-head-disease/fact-sheet?wbdisable=false"},
    "yhv_diagnosis": {"title": "WOAH · Chẩn đoán YHV genotype 1", "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.10._Yellowhead_genotype1.pdf"},
    "diagnosis": {"title": "WOAH · Chẩn đoán WSSV", "url": "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.09_WSSV.pdf"},
    "medicine": {"title": "WOAH · Sử dụng kháng sinh có trách nhiệm ở động vật thủy sản", "url": "https://www.woah.org/app/uploads/2023/03/2024-standards-amr-amu-agents-en-3.pdf"},
}

NOTICE = "Hướng xử lý tham khảo theo nhãn ảnh, chưa phải phác đồ điều trị. Ảnh, điểm phần trăm và bản đồ màu không xác nhận tác nhân. Chưa có số đo nước hoặc kết quả xét nghiệm để chọn thuốc và liều; không bảo đảm tôm sẽ hồi phục."
URGENT = "Nếu tôm nổi đầu, khó thở, bỏ ăn đồng loạt hoặc số chết tăng nhanh: kiểm tra oxy và hệ thống quạt/sục khí ngay, liên hệ cán bộ thú y thủy sản trong ngày; báo tình trạng đàn, số chết và số đo nước. Không chờ phân tích thêm ảnh mới xử lý."
MEDICINE_RULE = "Chỉ cân nhắc kháng sinh khi chuyên môn xác định nhiễm khuẩn; lựa chọn dựa trên chẩn đoán và kháng sinh đồ khi có thể. Dùng sản phẩm được phép cho đối tượng nuôi tại địa phương, theo chỉ định người có thẩm quyền và nhãn về liều, thời gian dùng, thời gian ngừng thuốc."
WATER_CHECKS = [
    {"Thông số": "Oxy hòa tan (DO)", "Theo dõi": "Đo tại ao, nhất là gần sáng hoặc khi tôm nổi đầu.", "Hướng xử lý": "Nếu thiếu oxy: kiểm tra và tăng quạt/sục khí phù hợp; đo lại sau can thiệp."},
    {"Thông số": "pH, nhiệt độ, độ mặn", "Theo dõi": "Ghi số đo và biến động sáng/chiều; so với nền ao, loài và giai đoạn nuôi.", "Hướng xử lý": "Ổn định từ từ theo số đo; tránh thay nước hoặc điều chỉnh đột ngột."},
    {"Thông số": "Kiềm, TAN/amoniac, nitrit và tình trạng đáy", "Theo dõi": "Kiểm tra bằng thiết bị/bộ thử; ghi cặn, thức ăn dư, mùi bất thường.", "Hướng xử lý": "Giảm chất hữu cơ dư và điều chỉnh cho ăn theo sức ăn. Nhờ kỹ thuật viên xác định nguyên nhân trước khi chọn hóa chất."},
]


def get_action_guidance(label: str) -> dict:
    """Return a JSON-safe snapshot; annotation labels stay distinct from diagnoses."""
    if label in {"D4_WSSV", "D4_Healthy"}:
        guide = get_action_guidance("WSSV" if label == "D4_WSSV" else "Healthy")
        guide["prediction"] = label
        guide["title"] = "D4 thử nghiệm · " + guide["title"]
        guide["notice"] = "D4 chỉ phản ánh nhãn cộng đồng, chưa xác nhận loài hoặc tác nhân theo từng ảnh. " + guide["notice"]
        return guide
    guidance = {
        "version": VERSION, "reviewed_on": "2026-11-26", "prediction": str(label),
        "notice": NOTICE, "urgent": URGENT,
        "title": "Theo dõi và xác minh thêm",
        "immediate": ["Ghi sức ăn, hoạt động, số tôm chết và số đo nước vào Nhật ký ao; chụp thêm ảnh rõ mang, vỏ và toàn thân."],
        "water": ["Chưa xác định chất lượng nước từ ảnh. Đo thực tế trước khi xử lý.", "Chỉ cân nhắc thay một phần nước khi nguồn cấp đã kiểm soát an toàn và có kế hoạch thu gom/xử lý nước thải; tránh gây sốc và phát tán mầm bệnh."],
        "medicines": ["Chưa có căn cứ chọn thuốc từ nhãn này; không dùng kháng sinh phòng bệnh chỉ vì điểm mô hình.", MEDICINE_RULE],
        "confirm": ["Nếu có bất thường ở đàn, gửi mẫu theo hướng dẫn phòng xét nghiệm; không tự kết luận tôm khỏe từ một ảnh."],
        "avoid": ["Không đổ chất sát trùng mạnh vào ao đang có tôm theo liều khử trùng ao trống/nước thải; không trộn nhiều hóa chất khi chưa kiểm tra tương thích."],
        "water_checks": copy.deepcopy(WATER_CHECKS), "source_ids": ["water", "medicine"],
    }
    if label in {"D4_IMNV", "D4_TSV"}:
        agent = "IMNV" if label == "D4_IMNV" else "TSV"
        guidance["title"] = "Nghi dấu hiệu " + ("hoại tử cơ (IMNV)" if agent == "IMNV" else "hội chứng Taura (TSV)") + " · cần xét nghiệm"
        guidance["notice"] = "Nhãn cộng đồng của D4 chưa xác nhận tác nhân theo từng ảnh. " + NOTICE
        guidance["immediate"].append("Dùng dụng cụ riêng; hạn chế chuyển tôm và nước giữa các ao; liên hệ thú y thủy sản nếu số chết tăng hoặc đàn bỏ ăn.")
        guidance["water"] = ["Kiểm tra oxy, duy trì sục khí và ổn định môi trường theo số đo thực tế; điều chỉnh thức ăn theo sức ăn.", "Không xả trực tiếp nước ao nghi bệnh ra nguồn chung; trao đổi với chuyên môn về kiểm soát lây lan."]
        guidance["medicines"] = [("Theo CFIA, hội chứng Taura chưa có phương pháp điều trị. " if agent == "TSV" else "Chưa có căn cứ chọn thuốc điều trị IMNV từ ảnh này. ") + "Kháng sinh không diệt virus " + agent + ".", MEDICINE_RULE]
        guidance["confirm"] = ["Liên hệ phòng xét nghiệm để được hướng dẫn lấy mẫu và xét nghiệm " + agent + " bằng RT-PCR hoặc phương pháp phù hợp; màu cơ/vỏ trên ảnh không xác nhận tác nhân."]
        guidance["source_ids"].append("imnv" if agent == "IMNV" else "tsv")
    if label in {"BG", "Black Gill", "BG_WSSV"}:
        guidance["title"] = "Nghi đen mang · ưu tiên kiểm tra mang và môi trường"
        guidance["immediate"].append("Đối chiếu mang trực tiếp; đen mang có nhiều nguyên nhân, không đồng nghĩa nhiễm khuẩn.")
        guidance["water"].append("Nếu nước/đáy xấu: kiểm soát thức ăn dư, giảm cặn hữu cơ theo quy trình ao; tránh khuấy bùn đáy và kiểm tra lại oxy.")
        guidance["confirm"] = ["Nhờ chuyên môn kiểm tra mang, sinh vật bám và môi trường; chỉ xét nghiệm tác nhân phù hợp với kết quả khám."]
        guidance["source_ids"].append("gill")
    if label in {"WSSV", "BG_WSSV"}:
        guidance["title"] = "Nghi đốm trắng · kiểm soát lây lan và xét nghiệm WSSV" if label == "WSSV" else "Nghi đen mang kèm đốm trắng · kiểm tra cả môi trường và WSSV"
        guidance["immediate"].extend([
            "Tách dụng cụ ao nghi bệnh; hạn chế di chuyển tôm, nước và dụng cụ sang ao khác.",
            "Thu gom tôm chết theo hướng dẫn thú y; nếu chết tăng nhanh, trao đổi ngay về phương án xử lý ổ bệnh/thu hoạch phù hợp.",
        ])
        guidance["water"] = ["Giữ môi trường ổn định, duy trì sục khí; điều chỉnh giảm thức ăn theo sức ăn thực tế để hạn chế nước xấu.", "Khi nghi bệnh truyền nhiễm: hạn chế trao đổi nước giữa các ao, không xả trực tiếp nước ao nghi bệnh ra nguồn chung. Khử trùng nước thải/ao sau xử lý ổ bệnh phải có quy trình riêng của chuyên môn."]
        guidance["medicines"] = ["WSSV là virus; chưa có thuốc điều trị đặc hiệu theo ICAR-CIBA. Kháng sinh không diệt WSSV. Cải thiện nước hỗ trợ giảm stress, không chữa khỏi nhiễm virus.", MEDICINE_RULE]
        guidance["confirm"].append("Liên hệ phòng xét nghiệm để lấy mẫu đúng cách và xét nghiệm PCR WSSV; đốm trắng còn có thể do nguyên nhân khác.")
        guidance["source_ids"].extend(["wssv", "diagnosis"])
    elif label == "Yellow Head":
        guidance["title"] = "Nghi đầu vàng · xác minh YHV và kiểm soát lây lan"
        guidance["immediate"].append("Dùng dụng cụ riêng; hạn chế chuyển tôm, nước và dụng cụ từ ao nghi bệnh sang ao khác; liên hệ chuyên môn khi có chết bất thường.")
        guidance["water"] = ["Ổn định môi trường và kiểm tra oxy; tránh thay nước đột ngột.", "Không xả nước nghi nhiễm trực tiếp ra nguồn chung; chuyên môn cần lập kế hoạch kiểm soát và xử lý nước thải."]
        guidance["medicines"] = ["Theo CFIA, bệnh đầu vàng chưa có phương pháp điều trị đặc hiệu. Kháng sinh không diệt virus YHV; không dùng thuốc chỉ vì vùng đầu có màu vàng trên ảnh.", MEDICINE_RULE]
        guidance["confirm"] = ["Màu đầu vàng không đủ chẩn đoán; liên hệ phòng xét nghiệm để được hướng dẫn lấy mẫu và xét nghiệm YHV (RT-PCR hoặc phương pháp phù hợp)."]
        guidance["source_ids"].extend(["yhv", "yhv_diagnosis"])
    elif label == "White_Spot_Annotated":
        guidance["title"] = "Có chú thích đốm trắng · kiểm tra nguyên nhân trước khi xử lý"
        guidance["immediate"].append("Quan sát vỏ trực tiếp; nhãn D3 chỉ là vùng đốm được chú thích, chưa xác nhận WSSV.")
        guidance["confirm"] = ["Nếu thấy đốm kèm bỏ ăn/chết bất thường: liên hệ chuyên môn và xét nghiệm WSSV. Đốm trắng có thể do nguyên nhân ngoài virus."]
        guidance["water"].append("Nếu đàn có dấu hiệu bệnh truyền nhiễm, dùng dụng cụ riêng và không xả nước trực tiếp ra nguồn chung trong khi chờ kiểm tra.")
        guidance["source_ids"].extend(["diagnosis", "wssv"])
    elif label in {"Healthy", "No_White_Spot_Annotated"}:
        guidance["title"] = "Tiếp tục theo dõi sức khỏe và phòng bệnh"
        if label == "No_White_Spot_Annotated":
            guidance["immediate"].append("D3 không chú thích đốm trắng không có nghĩa tôm khỏe; tiếp tục kiểm tra mang, vỏ, sức ăn và tỷ lệ sống.")
        guidance["medicines"][0] = "Không chỉ định thuốc khi chưa có bằng chứng bệnh; duy trì quản lý ao, theo dõi và kiểm tra khi có bất thường."
    guidance["sources"] = [dict(SOURCES[key], id=key) for key in dict.fromkeys(guidance.pop("source_ids"))]
    return guidance


def render_action_guidance(label: str, snapshot: dict | None = None) -> None:
    import streamlit as st

    guide = snapshot if snapshot is not None else get_action_guidance(label)
    st.markdown("#### Hướng xử lý đề xuất")
    st.write("**" + guide["title"] + "**")
    st.caption(guide["notice"])
    st.warning(guide["urgent"])
    for title, key in [("1 · Việc cần làm trước", "immediate"), ("2 · Kiểm tra và xử lý nước", "water"), ("3 · Thuốc và điều kiện sử dụng", "medicines"), ("4 · Xác nhận và theo dõi", "confirm")]:
        st.markdown("**" + title + "**")
        for item in guide[key]:
            st.write("• " + item)
    st.markdown("**5 · Cần bổ sung gì trước khi quyết định xử lý?**")
    st.write("• Thông tin: tuổi tôm, sức ăn, số chết mỗi ngày, diễn biến bất thường và thuốc/hóa chất đã dùng; thêm ảnh rõ từng con, mang, vỏ và phần cơ nghi bất thường.")
    st.write("• Số đo: oxy hòa tan, pH sáng/chiều, nhiệt độ, độ mặn, kiềm, TAN/amoniac và nitrit; ghi thời điểm lấy mẫu.")
    st.write("• Khoáng, vitamin hoặc chế phẩm: chưa thể xác định loại cần bổ sung từ ảnh. Cần đánh giá khẩu phần, giai đoạn nuôi và số đo nước cùng kỹ thuật viên trước khi chọn sản phẩm hoặc liều dùng.")
    with st.expander("Bảng kiểm nước và điều cần tránh"):
        st.table(guide["water_checks"])
        for item in guide["avoid"]:
            st.write("• " + item)
        st.caption("Ứng dụng chưa có số đo nước của ao này; bảng trên không kết luận thông số nào đang bất thường. Ghi số đo và diễn biến sau can thiệp trong Công cụ → Nhật ký ao.")
    with st.expander("Tài liệu làm căn cứ cho hướng xử lý"):
        for source in guide["sources"]:
            st.markdown(f"[{source['title']}]({source['url']})")
        st.caption(f"Đối chiếu nguồn: {guide['reviewed_on']} · phiên bản nội dung {guide['version']}. Hướng dẫn nước cần được điều chỉnh theo loài, tuổi tôm và điều kiện ao thực tế.")


def guidance_html(guide: dict) -> str:
    esc = lambda value: html.escape(str(value), quote=True)
    sections = ""
    for title, key in [("Việc cần làm trước", "immediate"), ("Kiểm tra và xử lý nước", "water"), ("Thuốc và điều kiện sử dụng", "medicines"), ("Xác nhận và theo dõi", "confirm"), ("Điều cần tránh", "avoid")]:
        sections += f"<h3>{esc(title)}</h3><ul>" + "".join(f"<li>{esc(item)}</li>" for item in guide[key]) + "</ul>"
    checks = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in row.values()) + "</tr>" for row in guide["water_checks"])
    sources = "".join(f'<li><a href="{esc(source["url"])}">{esc(source["title"])}</a></li>' for source in guide["sources"])
    return f'<h2>Hướng xử lý đề xuất</h2><strong>{esc(guide["title"])}</strong><p>{esc(guide["notice"])}</p><p class="caution">{esc(guide["urgent"])}</p>{sections}<table><thead><tr><th>Thông số</th><th>Theo dõi</th><th>Hướng xử lý</th></tr></thead><tbody>{checks}</tbody></table><h3>Tài liệu căn cứ</h3><ul>{sources}</ul><p class="small">Đối chiếu nguồn: {esc(guide["reviewed_on"])} · Phiên bản {esc(guide["version"])}</p>'
