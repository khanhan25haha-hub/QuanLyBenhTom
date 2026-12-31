"""Show the paired D2 retraining run and its per-image comparison."""
import json

import pandas as pd
import streamlit as st

_LABELS = {
    "D4_Healthy": "Nhãn khỏe",
    "D4_IMNV": "IMNV",
    "D4_TSV": "Taura (TSV)",
    "D4_WSSV": "Đốm trắng (WSSV)",
}


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.fragment(run_every="5s")
def render_d2_comparison(root):
    run = root / "experiments/d2_doi_chung_2026-12-01"
    if not run.is_dir():
        return

    st.subheader("So sánh D2 trước và sau rà soát")
    st.caption("Cùng năm mô hình và seed. D2 cũ có 141 ảnh train, D2 đã rà soát có 140. Hai nhánh dùng cùng 31 ảnh validation và 30 ảnh test.")
    report = _read_json(run / "doi_chieu.json")
    if not report:
        for branch, label in (("cu", "D2 cũ"), ("ra_soat", "D2 đã rà soát")):
            cnn = _read_json(run / branch / "cnn/completion.json")
            probe = _read_json(run / branch / "dinov2/completion.json")
            completed_cnn = len(list((run / branch / "cnn").glob("*/*/test_report.json")))
            completed = completed_cnn + probe.get("completed", 0)
            progress = _read_json(run / branch / "cnn/progress.json")
            if progress and not cnn:
                st.caption(f"{label} · {progress['model']} · epoch {progress['epoch']}/{progress['max_epochs']}")
            st.progress(completed / 5, text=f"{label} · {completed}/5 mô hình đã hoàn tất")
            if cnn.get("failures") or probe.get("failures"):
                st.warning(f"{label} gặp lỗi huấn luyện. Đang chờ kiểm tra nhật ký.")
        return

    with st.expander("Cấu hình dùng chung và cách đối chiếu"):
        st.write(f"Seed {report['seed']}. Bốn CNN khởi tạo từ ImageNet và dùng 140 lượt lấy mẫu mỗi epoch ở cả hai nhánh. Mỗi CNN chạy tối đa 6 epoch, chọn checkpoint theo validation.")
        st.write("DINOv2 dùng cùng bộ trích đặc trưng, cùng danh sách siêu tham số và cùng nhóm ảnh trong mỗi fold cho những ảnh được giữ lại.")
        st.write("Cả hai nhánh dùng cùng 30 ảnh test, cùng nhãn và SHA-256 từng ảnh. Ảnh bị loại chỉ thuộc tập train.")
    rows = report["models"]
    st.dataframe(pd.DataFrame([{
        "Mô hình": row["model"],
        "D2 cũ": f"{row['old_correct']}/30 ({row['old_correct'] / 30:.2%})",
        "D2 đã rà soát": f"{row['new_correct']}/30 ({row['new_correct'] / 30:.2%})",
        "Thay đổi (điểm %)": round((row["new_correct"] - row["old_correct"]) * 100 / 30, 2),
        "Macro-F1 cũ": f"{row['old_macro_f1']:.2%}",
        "Macro-F1 mới": f"{row['new_macro_f1']:.2%}",
        "Sai → đúng": row["fixed"],
        "Đúng → sai": row["regressed"],
    } for row in rows]), hide_index=True, width="stretch")
    declines = sum(row["new_correct"] < row["old_correct"] for row in rows)
    ties = sum(row["new_correct"] == row["old_correct"] for row in rows)
    st.write(f"Trên 30 ảnh test, {declines}/5 mô hình giảm Accuracy, {ties}/5 giữ nguyên và {5 - declines - ties}/5 tăng.")
    st.caption("Một ảnh đúng tương ứng 3,33 điểm phần trăm. Đây là kết quả với một seed và một tập test.")

    detail_path = run / "du_doan_30_anh.csv"
    if detail_path.is_file():
        chosen = st.selectbox("Xem dự đoán theo từng ảnh", [row["model"] for row in rows], key="d2_ablation_model")
        detail = pd.read_csv(detail_path)
        detail = detail.loc[detail["model"].eq(chosen)].drop(columns="model")
        columns = {"image": "Tệp ảnh", "true_label": "Nhãn nguồn", "old_prediction": "D2 cũ",
                   "new_prediction": "D2 đã rà soát", "result": "Đối chiếu"}
        for key in ("true_label", "old_prediction", "new_prediction"):
            detail[key] = detail[key].map(_LABELS)
        st.dataframe(detail.rename(columns=columns), hide_index=True, width="stretch")
        st.download_button("Tải dự đoán của cả 5 mô hình", detail_path.read_bytes(),
                           file_name=detail_path.name, mime="text/csv", key="download_d2_ablation")
    _render_external_photo_check(root)
    _render_d2_multisource(
        root, "d2_imnv_pcr_doi_chung_2026-12-05",
        "EfficientNet-B0 · IMNV và ảnh đối chứng bụng–đuôi", expanded=True,
    )
    _render_d2_multisource(
        root, "d2_imnv_co_bung_duoi_2026-12-01",
        "EfficientNet-B0 · Ảnh IMNV vùng cơ bụng và đuôi",
    )
    _render_d2_multisource(
        root, "d2_giam_nham_imnv_taura_2026-12-01",
        "EfficientNet-B0 · Đối chiếu IMNV và Taura",
    )
    _render_d2_multisource(
        root, "d2_giam_nham_khoe_2026-12-01",
        "EfficientNet-B0 · Kiểm tra lỗi gọi tôm bệnh là khỏe",
    )
    _render_d2_multisource(
        root, "d2_anh_nhieu_nguon_2026-12-01",
        "EfficientNet-B0 · Đợt bổ sung ảnh từ nhiều nguồn",
    )


def _render_external_photo_check(root):
    directory = root / "reports/kiem_tra_web_d2_anh_ngoai_2026-12-01"
    result_path = directory / "ket_qua_web.json"
    payload = _read_json(result_path)
    if not payload:
        return

    with st.expander("EfficientNet-B0 · Kiểm tra ảnh tôm thẻ ngoài dữ liệu"):
        rows = payload["results"]
        matched = sum(row["matches_source"] for row in rows)
        st.write(f"Khớp nhãn nguồn **{matched}/{len(rows)} ảnh**.")
        st.caption("Các ảnh tham khảo đã qua rà trùng SHA-256 và pHash theo manifest của đồ án. Đây là phép thử trên các ảnh đã chọn.")
        st.dataframe(pd.DataFrame([{
            "Ảnh nguồn": row["source"],
            "Nhãn nguồn": _LABELS[row["expected_label"]],
            "Web dự đoán": _LABELS[row["prediction"]],
            "Điểm mô hình": f"{row['model_score']:.2%}",
            "Khớp nguồn": "Có" if row["matches_source"] else "Không",
        } for row in rows]), hide_index=True, width="stretch")
        selected = st.selectbox("Ảnh kiểm tra", rows, format_func=lambda row: row["source"])
        st.image(str(directory / selected["filename"]), caption=selected["source"], width="stretch")
        st.write(selected["source_note"])
        st.markdown(f"[Mở bài báo và hình gốc]({selected['url']})")
        st.download_button("Tải kết quả kiểm tra ảnh ngoài dữ liệu", result_path.read_bytes(),
                           file_name=result_path.name, mime="application/json")

        trial_folder = root / "experiments/d2_bo_sung_anh_2026-12-01"
        trial_path = trial_folder / "ket_qua_web.json"
        trial = _read_json(trial_path)
        if trial:
            st.markdown("#### Sau khi bổ sung ảnh train")
            total = len(trial["results"])
            st.write(f"Khớp nhãn nguồn trước bổ sung **{trial['before_matches']}/{total} ảnh**, sau bổ sung **{trial['after_matches']}/{total} ảnh**.")
            st.caption("Bản thử nghiệm được chạy lại trên đúng năm ảnh đã giữ ngoài tập huấn luyện.")
            st.dataframe(pd.DataFrame([{
                "Ảnh nguồn": row["source"],
                "Nhãn nguồn": _LABELS[row["label"]],
                "Trước bổ sung": _LABELS[row["before"]],
                "Sau bổ sung": _LABELS[row["after"]],
                "Điểm sau bổ sung": f"{row['after_score']:.2%}",
                "Khớp nguồn": "Có" if row["matches_source"] else "Không",
            } for row in trial["results"]]), hide_index=True, width="stretch")
            st.caption(f"Tập test nội bộ giữ nguyên: {trial['test_old_correct']}/{trial['test_n']} ảnh đúng trước bổ sung và {trial['test_correct']}/{trial['test_n']} sau bổ sung.")
            st.download_button("Tải đối chiếu trước và sau bổ sung ảnh", trial_path.read_bytes(),
                               file_name="doi_chieu_bo_sung_anh_d2.json", mime="application/json")


def _render_d2_multisource(root, run, title, *, expanded=False):
    path = root / "experiments" / run / "ket_qua_web.json"
    report = _read_json(path)
    if not report:
        return

    with st.expander(title, expanded=expanded):
        additions = ", ".join(f"{count} ảnh {_LABELS['D4_' + label]}"
                              for label, count in report["new_training"].items())
        st.write(f"Huấn luyện trên **{report['train_count']} ảnh**. Đợt này thêm {additions}.")
        n = report["test_n"]
        st.write(f"Cùng {n} ảnh test nội bộ, bản đang dùng đúng **{report['test_old']}/{n}** "
                 f"và bản thử đúng **{report['test_new']}/{n}**.")
        st.caption("Bản thử được kiểm tra qua màn hình Phân tích ảnh. Bản mặc định là D2 đã rà soát.")
        if run == "d2_imnv_pcr_doi_chung_2026-12-05":
            st.caption("Bài nguồn IMNV báo cáo PCR theo nhóm hoặc giai đoạn. Hồ sơ công khai "
                       "chưa cho phép đối chiếu mã xét nghiệm của từng cá thể trong các ảnh mới.")
        pair_check = "pair_loss_weight" in report
        region_check = "focus_region" in report
        if region_check:
            st.caption(f"Ảnh train bổ sung từ {report['training_groups']} nguồn được cắt vào "
                       "vùng cơ bụng và đuôi. Bản thử ưu tiên phân biệt IMNV với Taura và đốm trắng.")
        if pair_check:
            st.caption(f"Đã loại {report['removed_reprint_count']} ảnh train nhận diện là bản cắt/lật "
                       "của một ảnh kiểm thử cũ.")
        if report.get("sensitivity_new"):
            metrics = []
            for key, label in (("sensitivity_old", "Bản đang dùng"), ("sensitivity_new", "Bản thử")):
                values = report[key]
                pair_counts = {
                    "IMNV → Taura": f"{values['imnv_called_tsv']}/{values['imnv_total']}",
                    "Taura → IMNV": f"{values['tsv_called_imnv']}/{values['tsv_total']}",
                } if pair_check else {}
                if region_check:
                    pair_counts["IMNV → Đốm trắng"] = f"{values['imnv_called_wssv']}/{values['imnv_total']}"
                metrics.append({
                    "Mô hình": label,
                    **pair_counts,
                    "Ảnh IMNV/Taura bị gọi là khỏe": f"{values['target_called_healthy']}/{values['target_total']}",
                    "Ảnh khỏe bị báo bệnh": f"{values['healthy_called_disease']}/{values['healthy_total']}",
                })
            st.dataframe(pd.DataFrame(metrics), hide_index=True, width="stretch")
        results = report["results"]
        for group in dict.fromkeys(row["group"] for row in results):
            items = [row for row in results if row["group"] == group]
            before = sum(row["baseline"]["label"] == row["expected"] for row in items)
            after = sum(row["candidate"]["label"] == row["expected"] for row in items)
            st.markdown(f"#### {group}")
            st.write(f"Khớp nhãn nguồn **{before}/{len(items)} → {after}/{len(items)} ảnh**.")
            target = [row for row in items if row["expected"] in {"D4_IMNV", "D4_TSV"}]
            if target and report.get("sensitivity_new"):
                baseline_missed = sum(row["baseline"]["label"] == "D4_Healthy" for row in target)
                candidate_missed = sum(row["candidate"]["label"] == "D4_Healthy" for row in target)
                st.caption(f"IMNV/Taura bị xếp vào nhãn khỏe {baseline_missed}/{len(target)} → "
                           f"{candidate_missed}/{len(target)} ảnh.")
            if pair_check:
                pairs = [("IMNV", "TSV"), ("TSV", "IMNV")]
                if region_check:
                    pairs.append(("IMNV", "WSSV"))
                for true, predicted in pairs:
                    expected = [row for row in items if row["expected"] == f"D4_{true}"]
                    if expected:
                        methods = ["baseline", "intermediate", "candidate"] if all(
                            "intermediate" in row for row in expected) else ["baseline", "candidate"]
                        counts = " → ".join(
                            f"{sum(row[method]['label'] == f'D4_{predicted}' for row in expected)}/{len(expected)}"
                            for method in methods)
                        baseline_order = " (đang dùng → thử trước → thử mới)" if len(methods) == 3 else ""
                        st.caption(f"{_LABELS[f'D4_{true}']} → {_LABELS[f'D4_{predicted}']}  {counts}{baseline_order}.")
            st.dataframe(pd.DataFrame([{
                "Ảnh nguồn": row["source"],
                "Nhãn nguồn": _LABELS[row["expected"]],
                "Bản đang dùng": _LABELS[row["baseline"]["label"]],
                **({"Bản thử trước": _LABELS[row["intermediate"]["label"]]}
                   if pair_check and "intermediate" in row else {}),
                "Bản thử": _LABELS[row["candidate"]["label"]],
                "Điểm bản thử": f"{row['candidate']['score']:.2%}",
                "Khớp nguồn": "Có" if row["candidate"]["label"] == row["expected"] else "Không",
            } for row in items]), hide_index=True, width="stretch")
        photo = st.selectbox("Ảnh đối chiếu", results, format_func=lambda row: row["source"],
                             key=f"photo_{run}")
        st.image(str(root / photo["path"]), caption=photo["source"], width="stretch")
        st.markdown(f"[Mở tài liệu và chú thích ảnh gốc]({photo['url']})")
        st.download_button("Tải kết quả đợt này", path.read_bytes(),
                           file_name=f"{run}.json", mime="application/json", key=f"download_{run}")

