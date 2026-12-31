"""Streamlit controls for reviewing estimated foreground and colour regions."""
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

from .pixel_regions import analyse_pixels, remove_background
from .vertical_range import vertical_range
from .presentation import label_name
from .action_guidance import get_action_guidance, render_action_guidance


def png(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@st.cache_data(max_entries=8, show_spinner=False)
def separated(raw, roi):
    with Image.open(io.BytesIO(raw)) as source:
        return remove_background(source.convert("RGB"), roi)


def render_pixel_panel(image, predictor=None, prediction_key=None):
    st.subheader("Phân tích vùng ảnh theo điểm ảnh")
    st.write("1 · Chọn vùng tôm → 2 · Tách nền và kiểm tra → 3 · Đo các vùng màu theo pixel.")
    st.info("Các vùng màu là gợi ý quan sát từ GrabCut và ngưỡng màu. Bàn tay, ánh đèn, nền hoặc bóng vẫn có thể bị chọn. Diện tích vùng màu không phải phần trăm mắc bệnh.")
    with st.expander("Mask bệnh · nguồn và phạm vi sử dụng"):
        st.write("Chưa có mask tổn thương đã đối chiếu đủ cho D1–D4. Các mask tiền cảnh hiện tại phục vụ tách nền và đo màu; 20 CNN đã huấn luyện là mô hình phân loại.")
        st.caption("Đã kiểm tra ZIP Mendeley: nhãn hộp chữ nhật; ZIP Kaggle: polygon toàn thân tôm. Các nguồn mask bệnh ứng viên còn cần tải và kiểm tra ranh giới.")
        source_report = Path(__file__).resolve().parents[1] / "reports/tim_mask_benh_2026-11-25/TÌM MASK BỆNH - KẾT QUẢ VÀ PHẠM VI.html"
        if source_report.is_file():
            st.download_button("Tải báo cáo nguồn mask bệnh", source_report.read_bytes(), file_name=source_report.name,
                               mime="text/html", key="download_lesion_mask_sources")
    if image is None:
        st.info("Tải ảnh tại 01 · Chọn ảnh để bắt đầu phân tích điểm ảnh.")
        return
    preview = image.copy()
    preview.thumbnail((1800, 1600))
    with st.container(width="stretch"):
        horizontal = st.slider("Giới hạn ngang vùng đo (%)", 0, 100, (0, 100), key="pixel_horizontal")
        picture_column, vertical_column = st.columns([12, 1], gap="small")
        with vertical_column:
            vertical = vertical_range(max(180, preview.height), aspect_ratio=preview.height / preview.width)
        roi = (horizontal[0] / 100, vertical[0] / 100, horizontal[1] / 100, vertical[1] / 100)
        draw = ImageDraw.Draw(preview)
        draw.rectangle((roi[0] * (preview.width - 1), roi[1] * (preview.height - 1), roi[2] * (preview.width - 1), roi[3] * (preview.height - 1)), outline=(101, 224, 202), width=max(3, preview.width // 250))
        picture_column.image(preview, caption="Khung xanh là vùng khởi tạo; kéo giới hạn để giảm nền hoặc bàn tay", width="stretch")
    st.caption("Vùng đo này dùng cho bảng điểm ảnh bên dưới. Dự đoán mô hình ở tab Kết quả dùng ảnh đã tải và chính sách đầu vào của checkpoint.")
    raw = png(image)
    digest = hashlib.sha256(raw).hexdigest()
    signature = (digest, roi)
    analysis_signature = (signature, prediction_key)
    invalid = horizontal[1] - horizontal[0] < 4 or vertical[1] - vertical[0] < 4
    if st.button("Tách nền ảnh tôm", key="remove_pixel_background", type="primary", disabled=invalid):
        with st.spinner("Đang tách nền trong vùng quan sát..."):
            try:
                background = separated(raw, roi)
                st.session_state["pixel_background"] = (signature, background)
            except (ValueError, OSError) as error:
                st.error(str(error))
    background_saved = st.session_state.get("pixel_background")
    if not background_saved or background_saved[0] != signature:
        st.caption("Bấm Tách nền ảnh tôm trước khi phân tích điểm ảnh. Nếu còn bàn tay hoặc nền, chỉnh khung rồi tách lại.")
        return
    background = background_saved[1]
    if not background["background_removed"]:
        st.warning(background["quality"]["warning"] + " Hãy chỉnh khung và tách lại trước khi đo điểm ảnh.")
        return
    before, after = st.columns(2)
    before.image(image, caption="Ảnh trước tách nền", width="stretch")
    after.image(background["cutout"], caption="Ảnh sau tách nền · kiểm tra phần tôm được giữ lại", width="stretch")
    st.download_button("Tải ảnh tôm đã tách nền (PNG)", png(background["cutout"]),
                       file_name="ẢNH TÔM ĐÃ TÁCH NỀN.png", mime="image/png", key="download_shrimp_cutout")
    if st.button("Phân tích vùng điểm ảnh", key="run_pixel_measurement", type="primary"):
        with st.spinner("Đang đo điểm ảnh và chạy mô hình của loài đã chọn..."):
            result = analyse_pixels(image, roi, background=background)
            try:
                result["primary_prediction"] = predictor() if predictor is not None else None
            except (RuntimeError, ValueError, OSError) as error:
                result["primary_prediction"] = None
                result["prediction_error"] = str(error)
            st.session_state["pixel_analysis"] = (analysis_signature, result)
    saved = st.session_state.get("pixel_analysis")
    if not saved or saved[0] != analysis_signature:
        st.caption("Bấm Phân tích vùng điểm ảnh sau khi chọn vùng quan sát.")
        return
    result = saved[1]
    quality = result["quality"]
    if not quality["valid_estimate"]:
        st.warning(quality["warning"] + " Chưa hiển thị tỷ lệ diện tích; hãy chỉnh khung và đo lại.")
    c1, c2, c3 = st.columns(3)
    c1.image(image, caption="Ảnh gốc", width="stretch")
    c2.image(result["foreground_image"], caption="Tiền cảnh ước lượng · cần kiểm tra", width="stretch")
    c3.image(result["overlay"], caption="Vùng màu gợi ý · chưa là ranh giới bệnh", width="stretch")
    st.markdown("🟩 Viền xanh: tiền cảnh ước lượng · 🟦 Xanh ngọc: vùng sáng · 🩷 Hồng: sắc đỏ · 🟨 Vàng: vùng tối")
    rows = pd.DataFrame([{"Vùng đo": row["label"], "Số pixel": row["pixels"], "Số cụm": row["components"],
                          "Diện tích / tiền cảnh (%)": row["percent_of_estimated_foreground"]} for row in result["measurements"]])
    st.dataframe(rows.style.format({"Diện tích / tiền cảnh (%)": "{:.2f}"}, na_rep="Chưa xác định"), hide_index=True, width="stretch")
    st.caption("Đo trên lưới 224 × 224 sau tách nền; bỏ viền tiền cảnh 1 pixel và tính tương phản cục bộ chỉ trong tiền cảnh để giảm đốm sáng giả do nền. Tỷ lệ = pixel vùng màu / pixel tiền cảnh ước lượng × 100. Số cụm sáng chưa phải số đốm bệnh.")
    st.subheader("Kết quả từ ảnh gốc")
    primary = result.get("primary_prediction")
    guide = None
    if primary:
        st.write("**" + primary["species_name"] + " · " + label_name(primary["prediction"]) + "**")
        st.metric("Điểm mô hình cho kết quả dự đoán", f"{primary['confidence']:.2%}")
        st.caption("Đây là nhãn có điểm cao nhất trong các lớp mô hình đã học, chưa phải xác suất mắc bệnh được xác nhận. Mô hình dùng ảnh gốc theo chính sách huấn luyện; vùng đo thủ công dùng riêng cho phân tích pixel.")
        if primary.get("test_accuracy") is not None:
            st.caption(f"Tỷ lệ đúng trên tập test của mô hình: {primary['test_accuracy']:.2%}. Chỉ số này khác điểm dự đoán của ảnh hiện tại.")
        ranking = primary["probabilities"]
        if primary.get("tentative") or primary["confidence"] < .70 or (len(ranking) > 1 and ranking[0][1] - ranking[1][1] < .10):
            st.warning("Mô hình còn phân vân giữa các nhóm dấu hiệu. Cần ảnh rõ hơn và kiểm tra thực tế trước khi chọn cách xử lý.")
        st.write("**Vì sao có kết quả này?** Mô hình xếp nhóm dấu hiệu trên cao nhất trong các lớp đã học. Bảng pixel chỉ mô tả màu sáng, đỏ và tối; chưa xác định những vùng đó là tổn thương do bệnh nào.")
        guide = get_action_guidance(primary["prediction"])
        if not primary.get("tentative"):
            render_action_guidance(primary["prediction"], snapshot=guide)
    else:
        st.error("Chưa lấy được dự đoán từ mô hình. " + result.get("prediction_error", "Hãy chọn loài và mô hình có sẵn rồi phân tích lại."))
    with st.expander("Giới hạn của phân tích điểm ảnh"):
        st.write("Chưa có mask tổn thương chuẩn cho ba bộ hiện tại, nên chưa có điểm Dice/IoU bệnh. Vùng trắng, đỏ hoặc tối có nhiều nguyên nhân; cần đối chiếu chuyên môn và xét nghiệm phù hợp.")
    payload = {"image_sha256": digest, "roi": roi, "quality": quality, "measurements": result["measurements"],
               "interpretation": result["interpretation"], "background_removed_before_measurement": True,
               "measurement_policy": result["measurement_policy"], "interior_pixels_measured": result["interior_pixels_measured"],
               "disease_probability": None, "dice": None, "iou": None,
               "primary_prediction": primary, "action_guidance": guide}
    d1, d2 = st.columns(2)
    d1.download_button("Tải số liệu điểm ảnh", json.dumps(payload, ensure_ascii=False, indent=2),
                       file_name="PHÂN TÍCH ĐIỂM ẢNH.json", mime="application/json", key="download_pixel_json")
    d2.download_button("Tải mask tiền cảnh ước lượng", png(result["mask"]),
                       file_name="MASK TIỀN CẢNH ƯỚC LƯỢNG.png", mime="image/png", key="download_pixel_mask")
