"""Check numbered batch thumbnails against their original upload positions."""
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
import torch
from streamlit.testing.v1 import AppTest
torch.set_num_threads(4)
paths=sorted((ROOT/'data/processed/tiger_shrimp_bd/test').rglob('*.jpg'))[:2]
def upload(data,name):
    value=io.BytesIO(data);value.name=name;return value
files=[upload(paths[0].read_bytes(),'trung_ten.jpg'),upload(paths[0].read_bytes(),'anh_trung.jpg'),upload(b'invalid','anh_loi.jpg'),upload(paths[1].read_bytes(),'trung_ten.jpg')]
ready=False
def uploader(label,*args,**kwargs):
    if label=='Ảnh tôm cần phân tích':
        assert kwargs['accept_multiple_files']
        return files if ready else []
    return None
with patch('streamlit.file_uploader',side_effect=uploader),patch('shrimp_ml.casebook.list_cases',return_value=[]),patch('shrimp_ml.casebook.save_case',side_effect=AssertionError('No history writes')) as save:
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    assert not app.exception,[e.message for e in app.exception]
    next(t for t in app.toggle if t.label=='Chọn bộ dữ liệu thủ công').set_value(True).run()
    ready=True
    app.run()
    next(b for b in app.button if b.label=='Phân tích nhiều ảnh').click().run()
    assert not app.exception,[e.message for e in app.exception]
    _,rows_by_dataset,issues,details_by_dataset=app.session_state['batch_result']
    assert app.session_state['analysis_navigation']=='02 · Kết quả'
    rows=rows_by_dataset['tiger_shrimp_bd']
    assert [r['Hình số'] for r in rows]==[1,4],rows
    assert all(r['Tên ảnh']=='trung_ten.jpg' for r in rows)
    assert all(r['Dự đoán'] and r['Dấu hiệu cần đối chiếu'] and 0<=r['Điểm nhãn (%)']<=100 for r in rows)
    assert all(t.label!='Nhiều ảnh' for t in app.tabs)
    result_tab=next(t for t in app.tabs if t.label=='02 · Kết quả')
    assert len(result_tab.get('vega_lite_chart'))==2
    assert any(m.value.startswith('**Hình 1**') for m in app.markdown)
    assert any(m.value.startswith('**Hình 4**') for m in app.markdown)
    thumbnails=next(t.value for t in app.dataframe if 'Ảnh dấu hiệu' in t.value.columns)
    assert thumbnails['Hình số'].tolist()==[1,4]
    from PIL import Image, ImageOps
    from shrimp_ml.demo_features import read_image
    import base64
    for idx,uri in enumerate(thumbnails['Ảnh dấu hiệu']):
        assert uri.startswith('data:image/png;base64,')
        thumb=Image.open(io.BytesIO(base64.b64decode(uri.split(',')[1]))).convert('RGB')
        expected=read_image(paths[idx].read_bytes()).copy()
        expected.thumbnail((240,180))
        assert thumb.size==expected.size and thumb.tobytes()==expected.tobytes()
    assert any(h.value.startswith('Hình 1 · ') for h in app.subheader)
    assert any('Nhãn đứng đầu của mô hình chính' in m.value for m in app.markdown)
    assert any(m.value=='#### Cách đọc vùng màu' for m in app.markdown)
    assert details_by_dataset['tiger_shrimp_bd'][1]['overlay'] is not None
    # On the second file this checkpoint may have no positive CAM activation.
    # The detail view must show the matching overlay or an explicit warning.
    assert any('Hình 2' in v and 'trùng' in v for v in issues)
    assert any('Hình 3' in v and 'không đọc' in v for v in issues)
    next(s for s in app.selectbox if s.label=='Hình cần xem chi tiết').select_index(1).run()
    assert not app.exception,[e.message for e in app.exception]
    assert any(h.value.startswith('Hình 4 · ') for h in app.subheader)
    current=details_by_dataset['tiger_shrimp_bd'][4]
    has_map=current['overlay'] is not None
    assert any('Không tạo được vùng nổi bật' in w.value for w in app.warning)==(not has_map)
    assert any(m.value=='#### Cách đọc vùng màu' for m in app.markdown)==has_map
    assert (current['heatmap_focus'] is not None)==has_map
    next(b for b in app.button if b.label=='Phóng to ảnh').click().run()
    assert not app.exception,[e.message for e in app.exception]
    assert any(b.label=='← Quay lại danh sách' for b in app.button)
    assert len(app.get('dialog'))==1
    next(b for b in app.button if b.label=='← Quay lại danh sách').click().run()
    assert not app.exception,[e.message for e in app.exception]
    assert not any(b.label=='← Quay lại danh sách' for b in app.button)
    assert any('Ảnh dấu hiệu' in f.value.columns for f in app.dataframe)
    assert app.session_state['batch_result'][1]['tiger_shrimp_bd']==rows
    original_uploads=files[:]
    files[:]=[files[3]]
    app.run()
    next(t for t in app.toggle if t.label=='Tự lưu khi có dự đoán').set_value(False).run()
    next(b for b in app.button if b.label=='Phân tích dấu hiệu').click().run()
    assert not app.exception,[e.message for e in app.exception]
    _,single_results,single_errors=app.session_state['shrimp_result']
    assert not single_errors
    single=single_results['tiger_shrimp_bd']
    batch=details_by_dataset['tiger_shrimp_bd'][4]
    for field in ('model_id','prediction','confidence','probabilities','test_accuracy','heatmap_focus'):
        assert single[field]==batch[field],field
    assert (single['overlay'] is None)==(batch['overlay'] is None)
    files[:]=original_uploads
    next(s for s in app.selectbox if s.label=='Bộ dữ liệu').set_value('whiteleg_external').run()
    assert not app.exception,[e.message for e in app.exception]
    assert not any(h.value.startswith('Hình ') for h in app.subheader)
    assert app.session_state["analysis_navigation"]=="02 · Kết quả"
    assert not any("Ảnh dấu hiệu" in f.value.columns for f in app.dataframe)
    warnings=[v.value for v in app.warning]
    assert any('Hình 2' in v and 'trùng' in v for v in warnings),warnings
    assert any('Hình 3' in v and 'không đọc' in v for v in warnings),warnings
    assert [int(v.value.split()[1]) for v in app.text if v.value.startswith("Hình ")]==[1,2,3,4]
    assert len([h for h in app.subheader if h.value.startswith("Tôm thẻ chân trắng")])==2
    assert len([c for c in app.caption if 'EfficientNet-B0' in c.value and 'khi biết loài' in c.value])==2,[c.value[:90] for c in app.caption]
    assert any(b.proto.label=='Tải kết quả' for b in app.get('download_button'))
    save.assert_not_called()
    files[:] = [files[0]] * 13
    app.run()
    assert not app.exception
    assert any('tối đa 12 ảnh' in warning.value for warning in app.warning)
    assert not any(b.label=='Phân tích nhiều ảnh' for b in app.button)
with patch('shrimp_ml.casebook.list_cases',return_value=[]),patch('shrimp_ml.casebook.save_case',side_effect=AssertionError('No history writes')) as store:
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    next(t for t in app.toggle if t.label=='Chọn bộ dữ liệu thủ công').set_value(True).run()
    picker=next(w for w in app.file_uploader if w.label=='Ảnh tôm cần phân tích')
    picker.set_value([(f'anh_{i}.jpg',p.read_bytes(),'image/jpeg') for i,p in enumerate(paths)]).run()
    next(b for b in app.button if b.label=='Phân tích nhiều ảnh').click().run()
    assert not app.exception and 'batch_result' in app.session_state
    app.session_state['analysis_navigation']='01 · Chọn ảnh'
    app.run()
    next(b for b in app.button if b.label=='Xóa tất cả ảnh').click().run()
    assert not app.exception and 'batch_result' not in app.session_state
    picker=next(w for w in app.file_uploader if w.label=='Ảnh tôm cần phân tích')
    assert not picker.value
    assert not any(b.label in {'Xóa tất cả ảnh','Phân tích nhiều ảnh'} for b in app.button)
    picker.upload('anh_moi.jpg',paths[0].read_bytes(),'image/jpeg').run()
    assert not app.exception and any(b.label=='Phân tích dấu hiệu' for b in app.button)
    store.assert_not_called()
result={'passed':True,'real_checkpoint_batch_inference':True,'original_upload_numbers':[1,4],'duplicate_filenames_supported':True,'duplicate_content_and_invalid_image_skipped_with_numbers':True,'thumbnail_and_full_prediction_rendered':True,'single_and_batch_prediction_match':True,'dataset_change_hides_stale_results':True,'clear_all_and_upload_again':True,'user_history_writes':0}
folder=ROOT/'reports/giao_dien_hai_loai_2026-11-26'
folder.mkdir(parents=True,exist_ok=True)
(folder/'kiem_tra_ket_qua_tung_anh.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result),flush=True)
