"""Case history with independent selections for viewing and deletion."""
import hashlib

from .casebook import CASE_ROOT, delete_cases


def render_case_table(cases: list[dict], root=CASE_ROOT) -> list[str]:
    import pandas as pd
    import streamlit as st

    if not cases:
        return []
    frame = pd.DataFrame([{
        "Xem kết quả": False,
        "Chọn xóa": False,
        "Ngày giờ": item["created_at"][:19].replace("T", " "),
        "Lượt tra cứu": (item.get("lookup_id") or "")[:8],
        "Ao": item["pond_code"], "Mẫu": item["sample_code"],
        "Cách lưu": "Tự động" if item.get("save_mode") == "automatic" else "Thủ công",
        "Dự đoán": item["prediction_name"],
        "Điểm (%)": round(item["confidence"] * 100, 2),
        "Trạng thái": item["review_status"],
    } for item in cases], index=[item["case_id"] for item in cases])
    # A changed filter/order/record list gets independent editor state. Hidden
    # full UUIDs bind a selection to the correct case rather than a short label.
    version = st.session_state.get("case_table_version", 0)
    table_key = "case_table_" + hashlib.sha256(repr((tuple(frame.index), version)).encode()).hexdigest()[:16]
    edited = st.data_editor(
        frame, hide_index=True, width="stretch", num_rows="fixed", key=table_key,
        disabled=[column for column in frame.columns if column not in {"Xem kết quả", "Chọn xóa"}],
        column_config={
            "Xem kết quả": st.column_config.CheckboxColumn("Xem kết quả", help="Tích để xem kết quả và ảnh của hồ sơ ngay bên dưới", default=False),
            "Chọn xóa": st.column_config.CheckboxColumn("Chọn xóa", help="Chỉ đánh dấu hồ sơ cần xóa; thao tác xem không chọn xóa", default=False),
        },
    )
    viewing = edited.index[edited["Xem kết quả"] == True].tolist()
    selected = edited.index[edited["Chọn xóa"] == True].tolist()
    st.caption(f"Đã chọn {len(selected)} hồ sơ để xóa. Chỉ các dòng được đánh dấu mới bị xóa.")
    confirmed = False
    if selected:
        st.warning(f"Sẽ xóa vĩnh viễn {len(selected)} hồ sơ cùng ảnh, phiếu HTML và ghi chú đã lưu. Thao tác này không thể hoàn tác trong ứng dụng.")
        confirmation_key = "confirm_case_delete_" + hashlib.sha256(repr((tuple(selected), version)).encode()).hexdigest()[:16]
        confirmed = st.checkbox("Tôi xác nhận xóa các hồ sơ đã chọn", key=confirmation_key)
    if st.button("Xóa hồ sơ đã chọn", type="primary", disabled=not selected or not confirmed, key="delete_selected_cases"):
        try:
            outcome = delete_cases(selected, root=root)
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Chưa xóa được hồ sơ: {error}")
            return viewing
        deleted = set(outcome["deleted"])
        if deleted:
            # Do not retain a 'saved' badge/update link to a deleted case.
            lookup = st.session_state.get("lookup_cases", {})
            st.session_state["lookup_cases"] = {key: case_id for key, case_id in lookup.items() if case_id not in deleted}
            st.session_state["case_table_version"] = version + 1
        st.session_state["case_delete_notice"] = {
            "deleted_count": len(deleted), "errors": outcome["errors"],
        }
        st.rerun()
    return viewing
