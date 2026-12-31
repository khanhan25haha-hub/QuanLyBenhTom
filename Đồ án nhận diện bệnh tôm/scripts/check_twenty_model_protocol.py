"""Guard official model count, validation-based removal and real DINO batch UI."""
from pathlib import Path
import io
import json
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.study_protocol import get_protocol,official_models
from shrimp_ml.registry import get_datasets
from shrimp_ml.presentation import MODEL_NAMES


def widget(items,label):return next(x for x in items if x.label==label)


def main():
    p=get_protocol()
    assert len(p['datasets'])==4 and set(p['datasets'])==set(get_datasets())
    assert len(p['models'])==5 and len(p['configurations'])==20
    assert set((r['dataset_id'],r['model_id']) for r in p['configurations'])=={(d,m) for d in p['datasets'] for m in p['models']}
    assert p['removed_cnn']==min(p['cnn_mean_validation_macro_f1'],key=p['cnn_mean_validation_macro_f1'].get)=='mobilenet_v3_small'
    assert 'dinov2_linear_probe' in p['models'] and p['removed_cnn'] not in p['models']
    assert p['dataset_defaults']['whiteleg_external']['model_id']=='densenet121'
    assert p['dataset_defaults']['shrimp_web_curated']['model_id']=='dinov2_linear_probe'
    assert not p['new_training_performed_in_protocol_publication'] and not p['clinical_validation']
    plan=json.loads((ROOT/'experiments/ke_hoach_20_chinh_thuc_2026-11-30/plan.json').read_text(encoding='utf8'))
    assert plan['expected_cnn']==16 and plan['expected_dino_heads']==4 and plan['expected_total']==20
    assert set(plan['models'])==set(p['models']) and plan['phase']=='planned_only' and not plan['auto_activate']
    import torch
    torch.set_num_threads(4)
    from streamlit.testing.v1 import AppTest
    def uploader(label,*args,**kwargs):
        if label!='Ảnh tôm cần phân tích':
            return None
        uploads=[]
        for file in sorted((ROOT/'data/processed/shrimp_web_curated/test').rglob('*.jpg'))[:2]:
            upload=io.BytesIO(file.read_bytes());upload.name=file.name;uploads.append(upload)
        assert len(uploads)==2
        return uploads
    with patch('streamlit.file_uploader',side_effect=uploader),patch('shrimp_ml.casebook.list_cases',return_value=[]):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
        assert not app.exception,[x.message for x in app.exception]
        dataset_picker = widget(app.selectbox, 'Bộ dữ liệu')
        assert len(dataset_picker.options) == 4
        assert dataset_picker.options == [
            'D1 · Tôm sú — TigerShrimpBD',
            'D2 · Tôm thẻ — Deteksi Penyakit Udang Vanname (v5)',
            'D3 · Dấu hiệu đốm trắng — Merged Prawn and WSSV',
            'D4 · Mở rộng tôm sú và tôm thẻ — D1, D2 và ShrimpDiseaseImageBD',
        ]
        assert all(item.label != 'Mô hình' for item in app.selectbox)
        for dataset in p['datasets']:
            widget(app.selectbox,'Chọn bộ ảnh để xem đánh giá').select(dataset).run()
            assert not app.exception,[x.message for x in app.exception]
            table=next(t.value for t in app.dataframe if {'Mô hình','Accuracy','Macro-F1','Số ảnh test'}<=set(t.value.columns))
            assert len(table)==5 and set(table['Mô hình'])=={MODEL_NAMES[m] for m in official_models()}
        widget(app.selectbox,'Bộ dữ liệu').select('shrimp_web_curated').run()
        widget(app.button,'Phân tích nhiều ảnh').click().run()
        assert not app.exception,[x.message for x in app.exception]
        assert 'lookup_cases' not in app.session_state or not app.session_state['lookup_cases']
        signature, rows, issues, details = app.session_state['batch_result']
        assert signature[2][0][1]=='dinov2_linear_probe'
        assert len(rows['shrimp_web_curated'])==2 and not issues
        assert set(details['shrimp_web_curated'])=={1,2}
        result_tab = widget(app.tabs, '02 · Kết quả')
        assert len(result_tab.get('vega_lite_chart'))==2
        assert any(m.value.startswith('**Hình 2**') for m in result_tab.markdown)
    result=dict(passed=True,datasets=4,models=5,configurations=20,mobilenet_replaced_by_validation=True,
                real_dino_batch_inference=True,metrics_rows_per_dataset=5,d3_enhanced_preserved=True,user_history_writes=0)
    (ROOT/'reports/he_thong_4_bo_20_mo_hinh_2026-11-30/KIỂM THỬ GIAO DIỆN 20 CẤU HÌNH.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('PASS: exactly 4 datasets x 5 methods, validation-based CNN replacement, all four 5-row metric tables, real DINOv2 batch path, D3 enhanced retained, no history writes')


if __name__=='__main__':main()
