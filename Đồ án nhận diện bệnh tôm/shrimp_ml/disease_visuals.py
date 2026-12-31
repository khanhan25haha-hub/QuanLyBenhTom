"""Verified reference photos and their source-caption annotations."""
import base64
import html
import json
import hashlib
from functools import lru_cache
from PIL import Image
from .paths import ROOT

ANNOTATIONS = ROOT / 'data/raw/reference_library_2026-11-26/annotations.json'
PHOTO_EVIDENCE = ROOT / 'config/photo_reference_evidence.json'
# Where to inspect, what can be confused, and the type of confirmation needed.
PROFILES = {
 'WSSV': ('Vỏ đầu ngực và thân', 'Đốm trắng; có con nhiễm không hiện đốm.', 'Đốm do khoáng/môi trường; màu đỏ không riêng WSSV.', 'PCR WSSV theo hướng dẫn phòng xét nghiệm.'),
 'RED_BODY': ('Thân, chân và quạt đuôi', 'Đối chiếu đỏ/hồng dưới ánh sáng tự nhiên.', 'Đây là dấu hiệu, không phải một tác nhân; tránh nhầm màu đèn.', 'Đánh giá đàn và nước; chuyên môn chọn xét nghiệm.'),
 'BG': ('Mang dưới vỏ đầu ngực', 'So sánh mang nâu/đen với mẫu đối chứng.', 'Bùn bám, chất lượng nước và nhiều tác nhân có thể gây sẫm mang.', 'Kiểm tra mang, soi mẫu và đo nước.'),
 'AHPND': ('Gan tụy và đường ruột', 'Gan tụy nhạt/teo, ruột ít thức ăn là dấu hiệu gợi ý.', 'Không đồng nhất AHPND với mọi trường hợp chết sớm hoặc Vibrio.', 'Mô bệnh học và xét nghiệm yếu tố độc lực phù hợp.'),
 'EHP': ('Mô gan tụy; tăng trưởng của đàn', 'Theo dõi chậm lớn, phân cỡ; tổn thương cần quan sát dưới kính.', 'Phân trắng và chậm lớn không đủ xác nhận EHP.', 'PCR EHP hoặc kiểm tra mô theo hướng dẫn.'),
 'TSV': ('Quạt đuôi, vỏ và phần phụ', 'Đỏ đuôi hoặc mảng sẫm trên vỏ tùy giai đoạn.', 'Màu đỏ/đen cũng có thể xuất hiện trong tình trạng khác.', 'Xét nghiệm TSV tại phòng xét nghiệm, thường bằng RT-PCR.'),
 'IMNV': ('Cơ bụng và đuôi', 'Cơ trắng đục khu trú hoặc lan rộng.', 'Phân biệt tổn thương cơ do vi khuẩn, stress hoặc thiếu oxy.', 'Xét nghiệm IMNV; phối hợp đánh giá mô nếu cần.'),
 'IHHNV': ('Hình thái chủy, vỏ; tốc độ tăng trưởng', 'Tôm thẻ có thể còi/dị hình; tôm sú có thể ít dấu hiệu.', 'Dị hình không đồng nghĩa nhiễm IHHNV.', 'Xét nghiệm tác nhân, đối chiếu loài và lịch sử đàn.'),
 'YHV1': ('Vùng đầu ngực, mang và gan tụy', 'Màu vàng/nhạt cần đối chiếu sức ăn và số chết.', 'Không chẩn đoán đầu vàng chỉ bằng màu đầu.', 'RT-PCR YHV hoặc phương pháp phòng xét nghiệm chỉ định.'),
 'DIV1': ('Gan tụy, ruột và tình trạng đàn', 'Dấu hiệu ngoài không đặc hiệu; xem hình và PCR tại nguồn.', 'Không suy ra DIV1 từ thân đỏ hoặc ruột rỗng.', 'Xét nghiệm DIV1 theo hướng dẫn phòng xét nghiệm.'),
 'NHP': ('Gan tụy và gốc chân bơi', 'Nguồn mô tả gan tụy giảm kích thước, gốc chân bơi sẫm.', 'Teo gan tụy/sẫm màu có thể do nguyên nhân khác.', 'Kiểm tra mô và tác nhân tại phòng xét nghiệm.'),
 'VIBRIO': ('Vỏ, phần phụ, cơ và cơ quan nghi tổn thương', 'Có thể giảm ăn, đỏ thân hoặc tổn thương; nhiều biểu hiện khác nhau.', 'Cơ trắng không riêng IMNV; Vibrio nói chung không đồng nghĩa AHPND.', 'Kiểm tra vi khuẩn và đánh giá chuyên môn trước khi chọn thuốc.'),
 'WFS': ('Phân trên mặt nước/khay ăn và đường ruột', 'Dải phân trắng; cần xem cả ruột và diễn biến của ao.', 'Không coi mọi phân trắng là EHP; không suy ra một tác nhân duy nhất.', 'Kiểm tra ruột, gan tụy, phân và môi trường.'),
 'BMN': ('Tuyến ruột giữa/gan tụy của ấu trùng', 'Theo dõi vùng gan tụy trắng đục ở giai đoạn sớm.', 'Không dùng ảnh tôm trưởng thành để xác nhận bệnh ở ấu trùng.', 'Kiểm tra mô và tác nhân; ghi rõ giai đoạn nuôi.'),
 'MBV': ('Mô gan tụy', 'Chậm lớn hoặc giảm ăn không đặc hiệu; thể vùi cần kính hiển vi.', 'Không thể nhận MBV từ ảnh ngoài thân.', 'Kiểm tra mô gan tụy và xét nghiệm tác nhân phù hợp.'),
 'HPV': ('Mô gan tụy', 'Có thể chậm lớn; cần thông tin tăng trưởng và mô học.', 'Phân biệt EHP, MBV và nguyên nhân dinh dưỡng.', 'Kiểm tra mô và xét nghiệm parvovirus theo hướng dẫn.'),
 'FOULING': ('Bề mặt, phần phụ và mang', 'Mảng bám dạng lông cần soi kiểm tra.', 'Phân biệt sinh vật bám, bùn và ánh phản xạ.', 'Soi mẫu bám, kiểm tra mang và chất lượng nước.'),
 'RMS': ('Diễn biến số chết của đàn', 'Ghi số chết theo ngày; ảnh đơn lẻ không thể hiện được hội chứng.', 'Không dùng tên hội chứng thay cho kết luận tác nhân.', 'Ghi nhật ký, đánh giá môi trường và lấy mẫu theo chuyên môn.'),
 'Healthy': ('Toàn thân và hành vi đàn', 'Đối chứng hình thái, không phải chứng nhận sạch bệnh.', 'Có thể mang mầm bệnh dù nhìn bình thường.', 'Tiếp tục theo dõi sức ăn, tăng trưởng và nước.'),
}


# Keep observation text aligned with the reviewed entries, without making them prediction classes.
from .catalog_additions import TIGER_ADDITIONS, WHITELEG_ADDITIONS

_OBSERVATION_AREAS = {
    'SOFT': 'Vỏ và thời điểm lột',
    'EROSION': 'Vỏ và phần phụ',
    'LUM': 'Ấu trùng và điều kiện ánh sáng',
    'TPD': 'Hậu ấu trùng, gan tụy và đường tiêu hóa',
    'VCMD': 'Cơ bụng và tình trạng đàn',
    'FUS': 'Vùng mang',
}
for _entry in (*TIGER_ADDITIONS, *WHITELEG_ADDITIONS):
    if _entry['code'] in _OBSERVATION_AREAS:
        PROFILES[_entry['code']] = (
            _OBSERVATION_AREAS[_entry['code']], _entry['watch'], _entry['confirm'],
            'Đối chiếu tài liệu nguồn và nhờ cán bộ chuyên môn xác minh.',
        )


def render_visual_guide(code, species):
    import streamlit as st
    p = PROFILES.get(code)
    if p is not None:
        st.markdown('**Nhìn ở đâu?** ' + p[0])
    render_reference_photos(code, species)
    if p is None:
        return
    with st.expander('Dấu hiệu, điểm dễ nhầm và cách kiểm tra'):
        st.write('**Cần quan sát:** '+p[1])
        st.write('**Dễ nhầm với:** '+p[2])
        st.write('**Xác minh:** '+p[3])
        st.write('**Cần ghi thêm:** loài, tuổi tôm, sức ăn, số chết theo ngày, số đo nước và thuốc/hóa chất đã dùng.')
        st.write('**Bước tiếp theo:** nếu đàn bỏ ăn, nổi đầu hoặc chết tăng, kiểm tra oxy/nước và liên hệ thú y thủy sản; lấy mẫu theo hướng dẫn, không chờ chỉ phân tích thêm ảnh.')
        st.write('**Thuốc:** ảnh minh họa không đủ để chọn thuốc hoặc liều. Chỉ dùng thuốc theo chẩn đoán, hướng dẫn chuyên môn và nhãn sản phẩm phù hợp.')


@lru_cache(maxsize=48)
def image_uri(path):
    return 'data:image/jpeg;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def photo_svg(item):
    path=ROOT/item['file']
    with Image.open(path) as im:w,h=im.size
    crop=item.get('crop',[0,0,w,h]); x,y,cw,ch=crop
    size=max(7,cw/40)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {cw} {ch}" width="100%" role="img" aria-label="{html.escape(item["title"],quote=True)}" style="max-height:430px;background:#102a34;border-radius:12px">', f'<image href="{image_uri(path)}" width="{w}" height="{h}"/>']
    for i,mark in enumerate(item['marks'],1):
        px,py=mark['point'];lx=max(x+size*2,px-size*4);ly=max(y+size*2,py-size*4)
        parts.extend([f'<line x1="{lx}" y1="{ly}" x2="{px}" y2="{py}" stroke="#ffcd68" stroke-width="{size/4}"/>',f'<circle cx="{px}" cy="{py}" r="{size/2}" fill="none" stroke="#ffcd68" stroke-width="{size/4}"/>',f'<circle cx="{lx}" cy="{ly}" r="{size*1.2}" fill="#ffcd68" stroke="#0c2733" stroke-width="{size/5}"/>',f'<text x="{lx}" y="{ly+size*.4}" font-size="{size*1.4}" text-anchor="middle" font-weight="bold" fill="#102a34">{i}</text>'])
    return ''.join(parts)+'</svg>'


def render_reference_photos(code,species):
    import streamlit as st
    records = json.loads(ANNOTATIONS.read_text(encoding='utf8')) if ANNOTATIONS.is_file() else []
    photos=[r for r in records if r['code']==code and r['species']==species]
    reviewed=json.loads(PHOTO_EVIDENCE.read_text(encoding='utf8'))['photos'] if PHOTO_EVIDENCE.is_file() else []
    accepted=[]
    for item in photos:
        proof=next((p for p in reviewed if p['file']==item['file'] and p['species']==species
                    and p['code']==code and p['sha256']==item['sha256']
                    and p['content_reviewed'] and p['hash_matches']),None)
        path = ROOT / item['file']
        if proof and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == proof['sha256']:
            accepted.append((item, proof))
    if len(accepted)<len(photos):
        st.caption('Một số ảnh đang chờ đối chiếu nguồn hoặc kiểm tra tệp; chưa dùng làm minh chứng trong mục này.')
    photos=accepted
    if not photos:
        st.caption('Chưa có ảnh minh họa đủ căn cứ cho mục này. Có thể mở tài liệu nguồn để đối chiếu dấu hiệu.')
        return False
    st.markdown('**Ảnh thật và vùng cần nhìn**')
    st.caption('Chấm vàng và số là chú thích thủ công theo ảnh/tài liệu nguồn, không phải kết quả phát hiện bệnh của mô hình. Các góc xem có thể cùng một ảnh gốc.')
    for index,(item,proof) in enumerate(photos,1):
        st.write(f'**Ảnh {index} · '+item['title']+'**')
        st.markdown(photo_svg(item),unsafe_allow_html=True)
        for number,mark in enumerate(item['marks'],1):st.write(f'**{number} →** '+mark['text'])
        st.caption(item['limitation'])
        st.markdown(f'[{proof["title"]}]({proof["reviewed_url"]})')
        st.caption('Đã đối chiếu chú thích nguồn ngày '+proof['reviewed_on']+'. '+proof['scope'])
        if proof.get('live_image_bytes_match'):
            st.caption('Tệp ảnh khớp SHA-256 với ảnh gốc tải lại trong lần kiểm tra nguồn.')
        else:
            st.caption('Đã kiểm tra toàn vẹn tệp lưu; chưa xác nhận lại được byte ảnh qua đường dẫn tải trực tiếp trong lần kiểm tra này.')
        with st.expander(f'Xem ảnh gốc và nguồn · {species} · {code} · {index}'):
            st.image(str(ROOT/item['file']),width='stretch')
            st.caption(item['rights']+' · Ảnh tham khảo, không đưa vào huấn luyện.')
    return True
