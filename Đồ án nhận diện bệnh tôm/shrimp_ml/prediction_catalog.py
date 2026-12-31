"""Join actual checkpoint scores to the same species catalog used in knowledge.

Untrained reference entries carry None, never a fabricated probability or zero.
Labels learned on one species are not borrowed for the other species.
"""
from .presentation import label_name

MODEL_LABELS = {
    'tiger_shrimp_bd': {'WSSV': 'WSSV', 'BG': 'Black Gill', 'YHV1': 'Yellow Head', 'Healthy': 'Healthy'},
    'whiteleg_external': {'WSSV': 'D4_WSSV', 'TSV': 'D4_TSV', 'IMNV': 'D4_IMNV', 'Healthy': 'D4_Healthy'},
}


TRAINED_NAMES = {"WSSV":"Đốm trắng","BG":"Đen mang","YHV1":"Đầu vàng","TSV":"Taura","IMNV":"Hoại tử cơ","Healthy":"Nhãn khỏe"}

def trained_rows(records, dataset):
    return [r for r in records if r['code'] in MODEL_LABELS[dataset] and r['code']!='Healthy']

def trained_filter(st, title, records, key):
    options = {"Tất cả":None, **{TRAINED_NAMES.get(r["code"],r["code"]):r["code"] for r in records}}
    return options[st.radio(title,list(options),horizontal=True,key=key)]

def prediction_catalog(dataset_id, probabilities):
    if dataset_id not in MODEL_LABELS:
        return []
    from .whiteleg_catalog import WHITELEG_DISEASES
    from .reference_catalog import TIGER_DISEASES
    records = TIGER_DISEASES if dataset_id == 'tiger_shrimp_bd' else WHITELEG_DISEASES
    records = [dict(record) for record in records]
    if dataset_id == 'whiteleg_external':
        records.append({'code': 'Healthy', 'name': 'Nhóm gán nhãn khỏe trong D2', 'group': 'Đối chứng nguồn',
                        'watch': 'Nhãn khỏe của nguồn không loại trừ bệnh sớm hoặc bệnh ngoài các lớp đã học.',
                        'url': '', 'source': 'Nhãn trong checkpoint đang dùng'})
    from .reference_evidence import attach_evidence
    attach_evidence(records, 'tiger' if dataset_id == 'tiger_shrimp_bd' else 'whiteleg')
    scores = dict(probabilities)
    mapped = set()
    for record in records:
        label = MODEL_LABELS[dataset_id].get(record['code'])
        available = label is not None and label in scores
        if available:
            mapped.add(label)
        record.update(model_label=label if available else None, model_score=100 * scores[label] if available else None,
                      prediction_status='Có điểm từ mô hình đang dùng' if available else 'Chưa có mô hình dự đoán',
                      display_name=(record['name'] + (' · ' + record['code'] if record['code'] != 'Healthy' else '')))
    # Never discard an actual model score if a future checkpoint adds a label
    # whose reference mapping has not been reviewed yet.
    for label, score in probabilities:
        if label not in mapped:
            records.append({'code': label, 'name': label_name(label), 'display_name': label_name(label),
                            'group': 'Nhãn nguồn', 'watch': 'Đối chiếu nhãn và tài liệu của checkpoint đang dùng.',
                            'url': '', 'model_label': label, 'model_score': score * 100,
                            'prediction_status': 'Có điểm từ mô hình đang dùng'})
    return sorted(records, key=lambda row: (row['model_score'] is None, -(row['model_score'] or 0), row['display_name']))


def render_prediction_catalog(dataset_id, probabilities):
    import streamlit as st
    import pandas as pd
    from .disease_knowledge import TOPICS, matches_record
    records = [r for r in prediction_catalog(dataset_id, probabilities) if r["model_score"] is not None]
    if not records:
        return False
    species = 'tôm sú' if dataset_id == 'tiger_shrimp_bd' else 'tôm thẻ'
    st.markdown(f'#### Danh mục bệnh và kết quả trên {species}')
    topic = trained_filter(st,"Nhóm bệnh cần xem",records,f"trained_result_{dataset_id}")
    query = st.text_input("Tìm bệnh trong kết quả", placeholder="Tên bệnh hoặc mã", key=f"result_catalog_query_{dataset_id}")
    filtered = [r for r in records if (not topic or r['code']==topic) and matches_record(r,query)]
    filtered.sort(key=lambda r: r.get('model_label') in {'Healthy', 'D4_Healthy'} or r['code']=='Healthy')
    st.caption(f"Hiển thị {len(filtered)}/{len(records)} nhãn có điểm dự đoán.")
    if not filtered:
        st.info('Không tìm thấy mục phù hợp. Chọn Tất cả hoặc đổi từ khóa.')
        return True
    frame = pd.DataFrame([{
        'Bệnh / dấu hiệu': r['display_name'], 'Điểm mô hình (%)': r['model_score'],
        'Khả năng dự đoán': r['prediction_status'], 'Nhóm tác nhân': r['group'],
        'Dấu hiệu cần đối chiếu': r['watch'], 'Tài liệu nguồn': r.get('url', ''),
        'Phạm vi nguồn': r.get('source_status', 'Chưa xác minh nội dung'),
    } for r in filtered])
    st.dataframe(frame.style.format({'Điểm mô hình (%)': '{:.2f}%'}, na_rep='—'),
                 hide_index=True, width='stretch', height=min(740, 36 * (len(frame) + 1) + 3),
                 column_config={
                     'Bệnh / dấu hiệu': st.column_config.TextColumn(width='large'),
                     'Khả năng dự đoán': st.column_config.TextColumn(width='medium'),
                     'Dấu hiệu cần đối chiếu': st.column_config.TextColumn(width='large'),
                     'Tài liệu nguồn': st.column_config.LinkColumn(display_text='Mở tài liệu'),
                 })
    from .reference_evidence import render_source_evidence
    with st.expander('Đọc căn cứ tài liệu của từng bệnh'):
        selected = st.selectbox('Bệnh cần xem minh chứng', filtered,
                               format_func=lambda r:r['display_name'], key=f'evidence_disease_{dataset_id}')
        render_source_evidence(selected, 'tiger' if dataset_id == 'tiger_shrimp_bd' else 'whiteleg')
    return True
