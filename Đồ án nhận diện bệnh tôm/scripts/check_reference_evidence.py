"""Check evidence coverage, unsupported-label behavior and actual source UI."""
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.reference_evidence import attach_evidence, evidence_for, evidence_manifest
from shrimp_ml.reference_catalog import TIGER_DISEASES
from shrimp_ml.whiteleg_catalog import WHITELEG_DISEASES
from shrimp_ml.prediction_catalog import prediction_catalog


def main():
    for species,catalog in [('tiger',TIGER_DISEASES),('whiteleg',WHITELEG_DISEASES)]:
        for record in catalog:
            proof=evidence_for(record['code'],species)
            if record['code']=='Healthy':
                assert proof is None and record['label_source']['url']==record['url']
            else:
                assert proof and proof['content_reviewed'] and proof['location'] and proof['supports'] and proof['limitation']
                assert record['url']==proof['url'] and not proof['confirms_uploaded_image'] and not proof['grants_training_rights']
                assert urlparse(proof['url']).hostname in {'www.woah.org','www.fao.org','www.ciba.res.in','www.cefas.co.uk','library.enaca.org','repository.seafdec.org.ph','pmc.ncbi.nlm.nih.gov','www.sciencedirect.com','enaca.org'}
    sources=evidence_manifest()['sources']
    assert len(sources)==25 and len({s['id'] for s in sources})==25
    for row in sources:
        assert row['confirms_uploaded_image'] is False and row['grants_training_rights'] is False
        assert row['url'].startswith('https://') and row['reviewed_on']
    unsupported=attach_evidence([{'code':'UNREVIEWED','url':'https://invalid.example/wrong-disease'}],'whiteleg')[0]
    assert unsupported['url']=='' and unsupported['evidence'] is None
    assert not evidence_for('NHP','tiger') and not evidence_for('HPV','whiteleg')
    scores=[('D4_WSSV',.4),('D4_TSV',.3),('D4_IMNV',.2),('D4_Healthy',.1)]
    rows=prediction_catalog('whiteleg_external',scores)
    assert sum(r['model_score'] is not None for r in rows)==4
    assert next(r for r in rows if r['code']=='Healthy')['url'].endswith('/dataset/5')
    assert all(r['model_score'] is None for r in rows if r['code'] in {'EHP','AHPND','BG','VIBRIO','BMN'})
    photos=json.loads((ROOT/'config/photo_reference_evidence.json').read_text(encoding='utf8'))['photos']
    from shrimp_ml.disease_visuals import ANNOTATIONS
    from collections import Counter
    annotations=json.loads(ANNOTATIONS.read_text(encoding='utf-8-sig'))
    def view(p):
        return (p['species'],p['code'],p['file'],p['sha256'])
    assert Counter(map(view, photos))==Counter(map(view, annotations)), 'Photo evidence and UI inventory differ'
    unique_files=len({p['file'] for p in photos})
    assert len(photos)==24 and unique_files==19
    derived={p['file'] for p in photos if not p['live_image_bytes_match']}
    assert derived=={
        'data/raw/reference_library_2026-11-26/ihhnv_intriago_fig1.jpg',
        'data/raw/reference_library_2026-11-26/wfs_aranguren_fig1.jpg',
        'data/raw/reference_library_2026-11-26/bg_jha_fig1b.jpg',
    }
    assert sum(p['live_image_bytes_match'] for p in photos)==21
    for photo in photos:
        assert photo['content_reviewed'] and photo['hash_matches']
        assert hashlib.sha256((ROOT/photo['file']).read_bytes()).hexdigest()==photo['sha256']
        assert photo['image_source_url'].startswith('https://')
        if not photo['live_image_bytes_match']:
            assert photo['reviewed_url'].startswith('https://') and photo['scope'] and photo['live_image_status']
            assert photo['file'].endswith('.jpg') and photo['actual_sha256']==photo['sha256']
        assert not photo['point_annotations_expert_validated'] and not photo['use_for_training']
    from streamlit.testing.v1 import AppTest
    with patch('shrimp_ml.casebook.list_cases',return_value=[]):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()
        app.session_state['main_navigation']='📚 Kiến thức & nguồn'
        app.session_state['knowledge_navigation']='Nguồn & kiểm toán'
        app.run()
        assert not app.exception,[x.message for x in app.exception]
        source_table=next(t.value for t in app.dataframe if 'Mục / trang' in t.value.columns)
        assert len(source_table)==len(sources) and source_table['Mở nguồn'].str.startswith('https://').all()
        assert any(b.proto.label=='Tải biên bản đối chiếu tài liệu' for b in app.get('download_button'))
        app.session_state['knowledge_navigation']='Bệnh trên tôm thẻ'
        app.run()
        assert not app.exception,[x.message for x in app.exception]
        text='\n'.join(x.value for x in app.markdown)
        assert 'Minh chứng và phạm vi của nguồn' in '\n'.join(e.label for e in app.expander)
        assert 'Nội dung đối chiếu' in text and 'không' in text
    out=ROOT/'reports/kiem_tra_minh_chung_24_luot_anh.json'
    out.write_text(json.dumps(dict(passed=True,reviewed_reference_records=len(sources),reference_photo_views=len(photos),
        unique_photo_files=unique_files,archived_byte_matches=21,derived_jpegs=len(derived),all_live_bytes_matched=False,unsupported_references_withheld=True,
        clinical_validation_claimed=False,new_diseases_trained=0,existing_prediction_scores_unchanged=True,
        real_streamlit_source_panel_rendered=True),ensure_ascii=False,indent=2),encoding='utf8')
    print('PASS: 25 source-content records, all species catalogs covered, unsupported source withheld, 24 views / 19 files, 21 archived byte matches, 3 reviewed JPEGs, four D2 scores only, real Streamlit evidence/source UI, no clinical validation or new training claimed')


if __name__=='__main__':main()
