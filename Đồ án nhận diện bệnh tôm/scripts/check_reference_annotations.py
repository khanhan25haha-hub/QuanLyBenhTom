"""Check species, source hashes, source-view crops and educational annotations."""
from pathlib import Path
import sys,json,hashlib,xml.etree.ElementTree as ET
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from PIL import Image
from shrimp_ml.disease_visuals import PROFILES,ANNOTATIONS,photo_svg
from shrimp_ml.reference_catalog import TIGER_DISEASES
from shrimp_ml.whiteleg_catalog import WHITELEG_DISEASES
from streamlit.testing.v1 import AppTest
rows=json.loads(ANNOTATIONS.read_text(encoding='utf8'))
for species,catalog in [('tiger',TIGER_DISEASES),('whiteleg',WHITELEG_DISEASES)]:
 for record in catalog:
  assert len(PROFILES[record['code']])==4 and all(PROFILES[record['code']]),record['code']
assert len(rows)==24 and len({r['file'] for r in rows})==19
for row in rows:
 p=ROOT/row['file'];assert row['use_for_training'] is False
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
 with Image.open(p) as im:w,h=im.size
 x,y,cw,ch=row['crop'];assert 0<=x<x+cw<=w and 0<=y<y+ch<=h,(row['file'],row['crop'],(w,h))
 assert row['marks'],row['code']
 for m in row['marks']:
  px,py=m['point'];assert x<=px<=x+cw and y<=py<=y+ch,(row['code'],m)
 ET.fromstring(photo_svg(row))
 assert row['url'].startswith('https://') and row['rights'] and row['credit']
 if row['code']=='WSSV' and row['species']=='whiteleg':assert x+cw<=205 # Only the shrimp panel, no crab or PCR.
with patch('shrimp_ml.casebook.list_cases',return_value=[]):
 app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
 assert not app.exception,[e.message for e in app.exception]
 app.session_state['main_navigation']='📚 Kiến thức & nguồn'
 app.run()
 assert not app.exception,[e.message for e in app.exception]
 markdown='\n'.join(m.value for m in app.markdown)
 assert '<image href=' in markdown and 'Ô (a): tôm thẻ' in markdown
 assert 'Sơ đồ vị trí' not in markdown and 'Sơ đồ vị trí' not in '\n'.join(c.value for c in app.caption)
 app.session_state['knowledge_navigation']='Bệnh trên tôm sú'
 app.run()
 assert not app.exception,[e.message for e in app.exception]
 tiger_text='\n'.join(m.value for m in app.markdown)
 assert all(' · '+code in tiger_text for code in ('YHV1','WSSV','BG'))
 assert 'Bệnh gan tụy do parvovirus' not in tiger_text
 next(r for r in app.radio if r.label=='Tra cứu nhanh tôm sú').set_value('Đen mang').run()
 assert not app.exception and ' · BG' in '\n'.join(m.value for m in app.markdown)
 assert ' · WSSV' not in '\n'.join(m.value for m in app.markdown)
 app.session_state['knowledge_navigation']='Bệnh trên tôm thẻ'
 app.run()
 assert any('Chấm vàng' in c.value for c in app.caption)
 next(r for r in app.radio if r.label=='Tra cứu nhanh tôm thẻ').set_value('Taura').run()
 assert not app.exception,[e.message for e in app.exception]
 text='\n'.join(m.value for m in app.markdown)
 assert ' · TSV' in text and ' · WSSV' not in text and 'Hội chứng phân trắng' not in text
 assert '<image href=' in text
 assert any(r['code']=='WFS' and r['species']=='whiteleg' for r in rows)
covered={(r['species'],r['code']) for r in rows}
missing={species:[r['code'] for r in catalog if (species,r['code']) not in covered] for species,catalog in [('whiteleg',WHITELEG_DISEASES),('tiger',TIGER_DISEASES)]}
evidence=dict(passed=True,annotated_views=len(rows),unique_original_photos=len({r['file'] for r in rows}),profiles_checked=len(WHITELEG_DISEASES)+len(TIGER_DISEASES),schematic_illustrations_removed=True,source_hashes_verified=True,coordinates_inside_source_views=True,actual_streamlit_render_and_filter_passed=True,models_changed=False,missing_species_specific_photos=missing,limitation='Annotations are manual educational pointers, not disease ground truth or segmentation masks. No visual browser QA in this test.')
folder=ROOT/'reports/giao_dien_hai_loai_2026-11-26'
(folder/'kiem_tra_anh_chi_dau_hieu.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(evidence),flush=True)