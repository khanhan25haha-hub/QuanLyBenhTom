"""Three independent datasets with five architectures each."""
import json
from .paths import ROOT
from .release import EXTERNAL_DATASET

DEMO_DATASET_IDS = ("tiger_shrimp_bd", EXTERNAL_DATASET, "shrimp_web_curated")


def get_protocol():
    value=json.loads((ROOT/'config/study_protocol.json').read_text(encoding='utf8'))
    pairs = [(x['dataset_id'],x['model_id']) for x in value['configurations']]
    expected = {(d,m) for d in DEMO_DATASET_IDS for m in value['models']}
    if (tuple(value['datasets']) != DEMO_DATASET_IDS or len(value['models']) != 5
            or len(pairs) != 15 or len(expected) != 15 or set(pairs) != expected):
        raise ValueError("Cần đúng 3 bộ độc lập, mỗi bộ đủ cùng 5 mô hình.")
    return value


def official_models():
    return tuple(get_protocol()['models'])


def comparison_models():
    return official_models()


def training_paths(dataset):
    import os
    if os.environ.get("SHRIMP_PROTOCOL") == "3x5":
        config = get_protocol()
        return ROOT / config["data_dirs"][dataset], ROOT / config["manifests"][dataset]
    return ROOT / "data/processed" / dataset, ROOT / "reports" / f"{dataset}_split_manifest.csv"


def render_study_protocol(dataset_ids):
    import pandas as pd
    import streamlit as st
    from .presentation import DATASETS, MODEL_NAMES

    value = get_protocol()
    configs = [row for row in value['configurations'] if row['dataset_id'] in dataset_ids]
    st.subheader(f"{len(dataset_ids)} bộ dữ liệu · {len(configs)} cấu hình đã đánh giá")
    st.caption("Mỗi bộ có tập train, validation và test riêng. Bảng dùng kết quả đã lưu của từng bộ.")
    with st.expander('Xem kết quả theo bộ dữ liệu và mô hình'):
        rows = [{
            'Bộ dữ liệu': DATASETS[row['dataset_id']]['title'],
            'Mô hình': MODEL_NAMES[row['model_id']],
            'Macro-F1 validation': row['validation_macro_f1'],
            'Accuracy test': row['test_accuracy'],
            'Đúng / tổng test': f"{row['test_correct']}/{row['test_n']}",
            'Nhãn đã học': ', '.join(row['class_names']),
        } for row in configs]
        st.dataframe(pd.DataFrame(rows).style.format({
            'Macro-F1 validation': '{:.2%}', 'Accuracy test': '{:.2%}',
        }), hide_index=True, width='stretch')
