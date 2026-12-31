"""Reviewed disease references, kept separate from ML and training-label evidence."""
import json
from functools import lru_cache
from .paths import ROOT

MANIFEST = ROOT / 'config/reference_evidence.json'


@lru_cache(maxsize=1)
def evidence_manifest():
    return json.loads(MANIFEST.read_text(encoding='utf8'))


def evidence_for(code, species):
    return next((r for r in evidence_manifest()['sources']
                 if code in r['codes'] and species in r['species'] and r['content_reviewed']), None)


def training_label_source(species):
    from .registry import get_datasets
    dataset = 'tiger_shrimp_bd' if species == 'tiger' else 'whiteleg_external'
    record = get_datasets()[dataset]
    return dict(url=record['source_url'], title=record['title'],
                limitation='Đây là nguồn nhãn huấn luyện, không xác nhận tác nhân trên ảnh người dùng.')


def attach_evidence(records, species):
    for record in records:
        evidence = evidence_for(record['code'], species)
        record['evidence'] = evidence
        record['label_source'] = training_label_source(species)
        if evidence:
            record.update(url=evidence['url'], source=evidence['title'],
                          source_status='Đã đối chiếu nội dung · '+evidence['reviewed_on'])
        elif record['code'] == 'Healthy':
            source = record['label_source']
            record.update(url=source['url'], source=source['title'], source_status='Nguồn nhãn đối chứng; không phải xác nhận sạch bệnh')
        else:
            # A future unsupported entry must not inherit a misleading verified link.
            record.update(url='', source='Chưa có nguồn nội dung được đối chiếu', source_status='Chưa xác minh nội dung')
    return records


def render_source_evidence(record, species):
    import streamlit as st
    evidence = record.get('evidence') or evidence_for(record['code'], species)
    with st.expander('Minh chứng và phạm vi của nguồn'):
        if evidence:
            st.markdown(f"**[{evidence['title']}]({evidence['url']})**")
            st.write('**Tìm trong tài liệu:** '+evidence['location'])
            st.write('**Nội dung đối chiếu:** '+evidence['supports'])
            st.write('**Giới hạn:** '+evidence['limitation'])
            st.caption(evidence['kind']+' · Đã đọc và đối chiếu nội dung ngày '+evidence['reviewed_on']+'. Nguồn này không xác nhận bệnh trên ảnh bạn vừa tải lên.')
        elif record['code'] != 'Healthy':
            st.warning('Chưa có tài liệu được đối chiếu nội dung cho mục này. Không sử dụng làm bằng chứng bệnh.')
        if record.get('model_label') or record.get('label') or record['code'] == 'Healthy' or record.get('candidate_label'):
            label_source = training_label_source(species)
            st.markdown(f"**Nguồn nhãn huấn luyện:** [{label_source['title']}]({label_source['url']})")
            st.caption(label_source['limitation'])


def render_source_audit():
    import streamlit as st
    import pandas as pd
    payload = evidence_manifest()
    st.markdown('### Tài liệu bệnh học đã đối chiếu')
    st.caption(payload['policy'])
    rows = payload['sources']
    st.dataframe(pd.DataFrame([{'Mã': ', '.join(r['codes']),
        'Loài trong danh mục': ' / '.join('Tôm sú' if s == 'tiger' else 'Tôm thẻ' for s in r['species']),
        'Tài liệu': r['title'], 'Mục / trang': r['location'], 'Loại bằng chứng': r['kind'],
        'Đối chiếu nội dung ngày': r['reviewed_on'], 'Mở nguồn': r['url']} for r in rows]),
        hide_index=True, width='stretch', column_config={'Mở nguồn':st.column_config.LinkColumn(display_text='Mở tài liệu gốc')})
    st.download_button('Tải biên bản đối chiếu tài liệu', MANIFEST.read_bytes(),
                       file_name='doi_chieu_tai_lieu_benh_tom_2026-11-30.json', mime='application/json', key='reference_evidence_download')
    audit_dir=ROOT/'reports/kiem_toan_tai_lieu_2026-11-30'
    if (audit_dir/'KIỂM TOÁN NGUỒN.json').is_file():
        audit=json.loads((audit_dir/'KIỂM TOÁN NGUỒN.json').read_text(encoding='utf8'))
        with st.expander('Kiểm tra liên kết và tệp ảnh gốc'):
            st.caption(f"{audit['photo_views']} góc xem từ {audit['unique_photo_files']} tệp ảnh. {audit['live_image_byte_matches']}/{audit['photo_views']} góc xem khớp byte với ảnh tải lại từ nguồn. Các góc xem cùng hình không phải các mẫu độc lập.")
            st.dataframe(pd.DataFrame([{'Đường dẫn':r['url'],'Mã HTTP':str(r.get('http_status','—')),
                'Trạng thái tải tự động':r['transport_status']} for r in audit['transport_checks']]),
                hide_index=True,width='stretch',column_config={'Đường dẫn':st.column_config.LinkColumn(display_text='Mở nguồn')})
            st.caption('Nguồn có thể chặn tải tự động dù đọc được bằng trình duyệt/công cụ tra cứu. Trạng thái HTTP không phải kiểm chứng bệnh học.')
            report=audit_dir/'BÁO CÁO KIỂM TOÁN NGUỒN.html'
            if report.is_file():st.download_button('Tải báo cáo kiểm toán nguồn',report.read_bytes(),file_name=report.name,mime='text/html',key='source_audit_report')
