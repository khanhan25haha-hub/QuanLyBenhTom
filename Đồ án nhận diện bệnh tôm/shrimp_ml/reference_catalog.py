"""Credited reference library; no changes to training labels or checkpoints."""
import json
from pathlib import Path
from .paths import ROOT
from .disease_knowledge import RED_BODY, TIGER_HEPATOPANCREAS, TOPICS, matches_record, render_disease_details
from .catalog_additions import TIGER_ADDITIONS
from .disease_visuals import render_visual_guide
from .reference_evidence import attach_evidence, render_source_evidence

LIBRARY = ROOT / 'data/raw/reference_library_2026-11-24'
OLD_LIBRARY = ROOT / 'data/raw/public_research_figures_2026-11-14'
WHITELEG_IMAGE_SOURCES = {
 'WSSV': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC9967711/#F1','source':'Nghiên cứu Veterinary World · Hình 1','species':'Penaeus vannamei','kind':'Ảnh tôm và PCR','description':'Khung ảnh tôm có vùng đuôi hồng/đỏ; hình ghép có vật mang và PCR. Đốm trắng không rõ ở ảnh này.','file':'data/raw/public_research_figures_2026-11-14/PMC9967711_Vetworld-16-111-g001.jpg'},
 'TSV': {'url':'https://units.fisheries.org/fhs/wp-content/uploads/sites/30/2017/08/6.2.2-Taura-2014.pdf#page=4','source':'American Fisheries Society · Hình 2, trang 4','species':'Litopenaeus vannamei','kind':'Ảnh toàn thân và mô học trong PDF','description':'Nguồn so sánh tôm trong giai đoạn cấp với tôm đối chứng; màu đỏ/sẫm có thể gặp ở nhiều tình trạng khác.'},
 'IMNV': {'url':'https://library.enaca.org/Health/FieldGuide/html/cv045im.htm','source':'NACA · Hướng dẫn nhận biết IMN, ảnh D. V. Lightner','species':'Penaeus vannamei','kind':'Ảnh cơ bụng/đuôi trong tài liệu nguồn','description':'Ảnh nguồn mô tả cơ bụng trắng đục. Dấu hiệu này cần phân biệt với thiếu oxy, stress hoặc nguyên nhân khác.'},
 'AHPND': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC11239581/#fig2','source':'Nghiên cứu mẫu tôm thẻ · Hình 2','species':'Penaeus vannamei','kind':'Mô học','description':'Vi ảnh so sánh các mô đối chứng và tổn thương trong nghiên cứu; ảnh toàn thân không cung cấp cùng loại thông tin.'},
 'EHP': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC10705197/#animals-13-03661-f001','source':'Cao và cộng sự, Animals 2023 · Hình 1','species':'Penaeus vannamei','kind':'Mô học gan tụy','description':'Vi ảnh chỉ bào tử và thay đổi mô gan tụy trong thí nghiệm. Không thể xác nhận EHP bằng màu sắc của ảnh toàn thân.'},
 'IHHNV': {'url':'https://ija.scholasticahq.com/article/122930-deformities-in-_litopenaeus-vannamei_-caused-by-infectious-hypodermal-and-hematopoietic-necrosis-viral-ihhnv-infection-in-intensive-grow-out-ponds-o','source':'Nghiên cứu biến dạng L. vannamei · Hình 1','species':'Litopenaeus vannamei','kind':'Ảnh hình thái và mô học tại nguồn','description':'Nguồn so sánh chủy thẳng/cong và hình thái cơ. Biến dạng cần được đối chiếu với xét nghiệm và lịch sử nuôi.'},
 'YHV1': {'url':'https://inspection.canada.ca/en/animal-health/aquatic-animals/diseases/reportable-diseases/yellow-head-disease/fact-sheet?wbdisable=true','source':'CFIA · Phiếu bệnh đầu vàng','species':'Penaeus monodon trong ảnh nguồn','kind':'Ảnh đối chiếu KHÁC LOÀI: tôm sú','description':'Nguồn có ảnh tôm sú đầu vàng và tôm đối chứng. Chưa có ảnh tôm thẻ được xác minh trong thư viện này; không gán ảnh tôm sú thành tôm thẻ.'},
 'DIV1': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC7485339/#F1','source':'Liao và cộng sự, Frontiers in Immunology 2020 · Hình 1','species':'Litopenaeus vannamei','kind':'Ảnh toàn thân và PCR','description':'So sánh gan tụy/ruột và viền bụng giữa đối chứng và mẫu nhiễm trong nghiên cứu; đây là hình ghép có PCR.'},
 'NHP': {'url':'https://library.enaca.org/Health/FieldGuide/html/cb001nhp.htm','source':'NACA · Hướng dẫn NHP, ảnh D. V. Lightner','species':'Penaeus vannamei','kind':'Ảnh toàn thân và gan tụy tại nguồn','description':'Nguồn mô tả vùng chân bơi sẫm và gan tụy giảm kích thước. Màu đen hoặc gan tụy teo không đặc hiệu cho NHP.'},
}
WHITELEG_IMAGE_SOURCES['RED_BODY'] = {
 'url': WHITELEG_IMAGE_SOURCES['WSSV']['url'],
 'source': WHITELEG_IMAGE_SOURCES['WSSV']['source'],
 'species': 'Penaeus vannamei', 'kind': 'Ảnh dấu hiệu trong nghiên cứu WSSV; không phải bộ dữ liệu đỏ thân riêng',
 'description': 'Tái sử dụng hình đối chiếu WSSV có vùng đuôi hồng/đỏ. Không coi màu đỏ là chẩn đoán WSSV hoặc một nhãn bệnh mới; ảnh này đã có trong thư viện, không tính là dữ liệu mới.',
 'file': WHITELEG_IMAGE_SOURCES['WSSV']['file'],
}
TIGER_DISEASES = [
 {'code':'WSSV','name':'Bệnh đốm trắng','group':'Virus','label':'WSSV','watch':'Quan sát các đốm trắng trên vỏ, nhất là vùng đầu; đốm có thể không hiện rõ và có nguyên nhân khác.','source':'WOAH · WSSV','url':'https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/2.2.09_WSSV.pdf'},
 {'code':'BG','name':'Dấu hiệu đen mang','group':'Nhóm dấu hiệu','label':'Black Gill','watch':'Đối chiếu màu mang và vùng mang với ảnh gốc. Đen mang là nhóm dấu hiệu, có thể liên quan nhiều nguyên nhân; mô hình không xác định tác nhân.','source':'TigerShrimpBD · nhãn Black Gill','url':'https://data.mendeley.com/datasets/9dj4sk5d55/1'},
 {'code':'YHV1','name':'Bệnh đầu vàng','group':'Virus','label':'Yellow Head','watch':'Quan sát màu vùng đầu và mang; ánh sáng, thức ăn và bệnh khác có thể làm màu thay đổi. D1 sử dụng nhãn Yellow Head của nguồn.','source':'CFIA · Ảnh tôm sú có dấu hiệu đầu vàng','url':WHITELEG_IMAGE_SOURCES['YHV1']['url']},
 {'code':'Healthy','name':'Nhóm gán nhãn khỏe trong D1','group':'Đối chứng nguồn','label':'Healthy','watch':'Dùng để đối chiếu hình thái trong bộ ảnh. Nhãn Healthy không bảo đảm mẫu hoàn toàn không mang mầm bệnh.','source':'TigerShrimpBD · nhãn Healthy','url':'https://data.mendeley.com/datasets/9dj4sk5d55/1'},
]
TIGER_DISEASES.extend([dict(RED_BODY), *(dict(row) for row in TIGER_HEPATOPANCREAS)])
TIGER_DISEASES.extend(dict(row) for row in TIGER_ADDITIONS)
attach_evidence(TIGER_DISEASES, 'tiger')
GITHUB_NOTES = {
 'eshaanmathakari/shrimpInfectionDetection':'Có tệp ảnh và notebook về WSSV. Tên thư mục gồm ảnh tăng cường; số tệp không phải số cá thể độc lập. Chưa thấy giấy phép chuẩn qua GitHub API, chưa xác minh loài từng ảnh hay độc lập với D3. Chỉ thêm liên kết để rà nguồn.',
 'SirishmaA1284/Shrimp-WSD-Detection-Using-CNN-LSTM':'Có ZIP COCO Merged Prawn and WSSV đã dùng làm nguồn D3 của dự án. Không tính là bộ dữ liệu mới hoặc nguồn độc lập. Giấy phép ZIP cần đọc từ nguồn Roboflow, tách với giấy phép mã trong repo.',
 'zrq132456/SDA-Net':'Mã nguồn tham khảo phương pháp; README nói không kèm dữ liệu. Liên kết lại D1/D2 nên không bổ sung ảnh độc lập. Không đưa nội dung hay dữ liệu về cá vào thư viện này.',
 'AbiamRemacheGonzalez/ImaShrimp-public':'Nghiên cứu hình thái P. vannamei và điểm mốc cơ thể; README ghi liên kết bộ dữ liệu chưa có. Bốn tệp ảnh minh họa không có nhãn bệnh. Không suy ra nhãn khỏe từ ảnh hình thái.',
}

def load_image_manifest():
 path=LIBRARY/'images.json'
 return json.loads(path.read_text(encoding='utf8')) if path.is_file() else []

def render_tiger_catalog():
 import streamlit as st
 st.markdown('## Tra cứu và đối chiếu dấu hiệu trên tôm sú')
 from .prediction_catalog import trained_rows,trained_filter
 trained=trained_rows(TIGER_DISEASES,"tiger_shrimp_bd")
 st.caption("D1 · Ba nhãn bệnh và dấu hiệu đã huấn luyện. Nhãn khỏe hiển thị riêng trong kết quả phân tích.")
 topic=trained_filter(st,"Tra cứu nhanh tôm sú",trained,"tiger_trained")
 a,b=st.columns([2,1]);query=a.text_input('Tìm bệnh hoặc dấu hiệu trên tôm sú',key='tiger_query')
 group=b.selectbox('Nhóm dấu hiệu tôm sú',['Tất cả']+sorted({x['group'] for x in trained}),key='tiger_group')
 rows=[x for x in trained if (not topic or topic==x["code"]) and matches_record(x,query,group)]
 st.caption(f'Đang hiển thị {len(rows)}/{len(trained)} bệnh và dấu hiệu đã học.')
 if not rows:st.info('Không tìm thấy mục phù hợp. Thử chọn Tất cả hoặc đổi từ khóa.')
 for i in range(0,len(rows),2):
  for col,item in zip(st.columns(2),rows[i:i+2]):
   with col.container(border=True):
    st.markdown(f"#### {item['name']} · {item['code']}")
    st.caption(item['group']+(' · Nhãn D1: '+item['label'] if item.get('label') else ' · Chỉ tra cứu, chưa có mô hình dự đoán'))
    st.write('**Điểm cần đối chiếu:** '+item['watch'])
    if item.get('confirm'):st.write('**Cần xác minh:** '+item['confirm'])
    render_visual_guide(item['code'], 'tiger')
    render_disease_details(item['code'])
    render_source_evidence(item, 'tiger')
 st.caption('Tài liệu bệnh học được đối chiếu nội dung ngày 30/11/2026. Mỗi mục là bệnh, hội chứng, dấu hiệu hoặc nhóm đối chứng như đã ghi; chưa bao quát mọi nguyên nhân.')


def render_github_sources():
 import streamlit as st
 st.markdown('### Nguồn tham khảo trên GitHub')
 st.caption('Đã đọc README và cây tệp ngày 24/11/2026. Nguồn tham khảo không tự trở thành dữ liệu đã kiểm chứng.')
 path=LIBRARY/'github_sources.json'
 if not path.is_file():
  st.info('Chưa có biên bản nguồn GitHub.');return
 rows=json.loads(path.read_text(encoding='utf8'))
 for item in rows:
  with st.expander(item['repo']):
   st.write(GITHUB_NOTES[item['repo']])
   st.markdown(f"[Mở kho GitHub]({item['url']}) · [Phiên bản đã kiểm tra]({item['url']}/tree/{item['commit']})")
   st.caption(f"{item['image_files']:,} tệp ảnh hiển thị trong cây Git ở phiên bản đã kiểm tra; không tính ảnh nằm trong ZIP. Giấy phép ảnh cần kiểm tra riêng.")
 st.download_button('Tải biên bản nguồn GitHub',data=path.read_bytes(),file_name='nguon_github_tom_2026-11-24.json',mime='application/json',key='github_source_download')
