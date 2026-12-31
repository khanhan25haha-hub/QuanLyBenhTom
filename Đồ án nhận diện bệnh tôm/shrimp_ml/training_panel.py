"""Read-only view of the saved twenty-configuration training progress."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .presentation import DATASETS, MODEL_NAMES


def render_training_progress(root, dataset_ids):
    from .study_protocol import render_study_protocol
    render_study_protocol(dataset_ids)
    with st.expander('Lưu trữ thí nghiệm trước đây',expanded=False):
        st.caption('Đợt nghiên cứu trước dùng bốn bộ dữ liệu. Kết quả này được lưu để đối chiếu lịch sử.')
        _render_historical_progress(root)


def _render_historical_progress(root):
    latest = Path(root) / "experiments/do_nhay_2026-11-29"
    sensitivity_run = (latest / "plan.json").is_file()
    run = latest if sensitivity_run else Path(root) / "experiments/huan_luyen_diem_anh_2026-11-25"
    if not (run / "plan.json").is_file():
        return
    title = "Tiến trình huấn luyện giảm bỏ sót · 20 CNN" if sensitivity_run else "Tiến trình huấn luyện 20 CNN · RGB + tiền cảnh"
    with st.expander(title, expanded=True):
        st.button("Cập nhật tiến trình huấn luyện", key="refresh_pixel_training")
        completed = 0
        try:
            table = pd.read_csv(run / "model_comparison.csv")
            completed = len(table.drop_duplicates(["dataset_id", "model_id"]))
        except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
            pass
        st.progress(min(completed / 20, 1.), text=f"Đã lưu kết quả {completed}/20 cấu hình · 5 kiến trúc × 4 bộ riêng")
        try:
            progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
            st.caption(f"Mốc gần nhất: {DATASETS.get(progress['dataset'], {}).get('title', progress['dataset'])} · {MODEL_NAMES.get(progress['model'], progress['model'])} · epoch {progress['epoch']}/{progress['max_epochs']} · cập nhật {progress['updated_at']}")
        except (OSError, ValueError, KeyError):
            pass
        if completed < 20:
            st.info("Bản demo đang dùng phiên bản đã hoàn tất trước đó. Phiên bản mới chỉ được kích hoạt sau khi đủ kết quả và kiểm chứng.")
        elif (run / ("KIỂM CHỨNG ĐỘ NHẠY.json" if sensitivity_run else "KIỂM CHỨNG 20 MÔ HÌNH.json")).is_file():
            st.success("Đã hoàn tất huấn luyện và kiểm chứng 20 cấu hình. Xem bảng kết quả theo từng bộ bên dưới.")
        else:
            st.info("Đã lưu đủ kết quả huấn luyện; đang chờ kiểm chứng suy luận và số liệu.")
        st.caption("Mask là tiền cảnh ước lượng từ GrabCut; chưa có mask tổn thương chuẩn để báo Dice/IoU bệnh.")
        if sensitivity_run:
            st.caption("Đợt 29/11: giữ nguyên 4 bộ và nhãn âm tính; thử giảm bỏ sót nhãn bệnh, đồng thời đo báo động giả. Không ép ảnh khỏe thành bệnh. Kết quả trên test nghiên cứu dùng lại, chưa xác nhận bệnh bằng xét nghiệm.")
            probe_status = Path(root) / "experiments/dinov2_do_nhay_2026-11-29/progress.json"
            try:
                status = json.loads(probe_status.read_text(encoding="utf8"))
                st.caption(f"DINOv2: đã huấn luyện lại {status['completed']}/{status['expected']} đầu phân loại; backbone giữ cố định.")
            except (OSError, ValueError, KeyError):
                st.caption("4 đầu phân loại DINOv2 sẽ được kiểm tra sau lượt 20 CNN.")
        report = run / ("KẾT QUẢ HUẤN LUYỆN GIẢM BỎ SÓT.html" if sensitivity_run else "KẾT QUẢ 20 MÔ HÌNH VÀ ĐIỂM ẢNH.html")
        if report.is_file():
            st.download_button("Tải báo cáo huấn luyện 24 mô hình" if sensitivity_run else "Tải báo cáo 20 mô hình và điểm ảnh", report.read_bytes(), file_name=report.name,
                               mime="text/html", key="download_twenty_pixel_models")
