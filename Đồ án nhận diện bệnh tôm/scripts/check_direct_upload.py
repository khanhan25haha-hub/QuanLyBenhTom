"""Validate direct-upload input boundaries and both app upload modes."""
from pathlib import Path
import sys,base64,io,json
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.direct_upload import decode_upload
from shrimp_ml.demo_features import read_image
from PIL import Image
from streamlit.testing.v1 import AppTest
formats=[('JPEG','.jpg'),('PNG','.png'),('WEBP','.webp'),('BMP','.bmp'),('TIFF','.tiff')]
for fmt,ext in formats:
 data=io.BytesIO();Image.new('RGB',(250,250),'green').save(data,format=fmt);raw=data.getvalue()
 payload=dict(name='ảnh tôm'+ext,size=len(raw),data=base64.b64encode(raw).decode())
 uploaded=decode_upload(payload);assert read_image(uploaded.getvalue()).size==(250,250)
for bad in [[],{},dict(name='x.jpg',size=1,data='not base64'),dict(name='x.exe',size=1,data='YQ=='),dict(name='x.jpg',size=10,data='YQ=='),dict(name='x.jpg',size=0,data='')]:
 try:decode_upload(bad)
 except ValueError:pass
 else:raise AssertionError('Invalid upload accepted')
assert decode_upload(None) is None
path=next((ROOT/'data/processed/tiger_shrimp_bd/test/Black Gill').glob('*.jpg'));raw=path.read_bytes()
payload=dict(name=path.name,size=len(raw),data=base64.b64encode(raw).decode())
with patch('shrimp_ml.casebook.save_case',side_effect=AssertionError('Unexpected write')) as store,patch('shrimp_ml.casebook.list_cases',return_value=[]),patch('shrimp_ml.direct_upload._component',return_value=payload),patch('streamlit.file_uploader',side_effect=lambda *a,**k:[] if k.get('accept_multiple_files') else None):
 app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
 assert not app.exception,[e.message for e in app.exception]
 assert not any('Ảnh thật và vùng cần nhìn' in m.value for m in app.markdown),'Heavy gallery should not render on upload page'
 assert not any(r.label=='Cách tải ảnh' for r in app.radio)
 assert any('?tai_anh=truc_tiep' in m.value for m in app.markdown)
 assert not any('Đã nhận ảnh:' in s.value for s in app.success)
 next(t for t in app.toggle if t.label=='Tự lưu khi có dự đoán').set_value(False).run()
 app.query_params['tai_anh']='truc_tiep'
 app.run()
 assert not app.exception,[e.message for e in app.exception]
 assert any('Đã nhận ảnh:' in s.value for s in app.success)
 assert any('Quay lại cách tải ảnh thông thường' in m.value for m in app.markdown)
 assert app.session_state['analysis_navigation']=='02 · Kết quả'
 item=app.session_state['ai_scans'][1][0]
 assert item[:2]==(path.name,raw) and item[2] is not None
 assert any('Tôm sú' in s.value or 'Tôm thẻ' in s.value for s in app.subheader)
 store.assert_not_called()
 app.session_state['main_navigation']='📚 Kiến thức & nguồn'
 app.run()
 assert not app.exception,[e.message for e in app.exception]
 assert any('Ảnh thật và vùng cần nhìn' in m.value for m in app.markdown),'Library must still render when opened'
result=dict(passed=True,accepted_image_formats=[f[0] for f in formats],invalid_payloads_rejected=True,direct_upload_app_preview=True,heavy_gallery_lazy_loading=True,user_case_history_writes=0)
(ROOT/'reports/kiem_tra_sua_tai_anh.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result),flush=True)
