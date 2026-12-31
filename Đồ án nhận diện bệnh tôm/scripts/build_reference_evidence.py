"""Record manual source-content review; HTTP checks never approve clinical claims.

Reviewed using the original publisher/authority pages on 2026-11-30.
The descriptions below are short paraphrases, not copied chapters.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime

WOAH = 'https://www.woah.org/fileadmin/Home/eng/Health_standards/aahm/current/'
CIBA = 'https://www.ciba.res.in/wp-content/uploads/2019/04/2017-Field-guide-for-diagnosis-prevention-and-control-of-diseases-of-shrimp-and-finfish-in-brackishwater-aquaculture.pdf'
FAO = 'https://www.fao.org/fishery/docs/DOCUMENT/aquaculture/CulturedSpecies/file/en/'
NACA = 'https://library.enaca.org/Health/FieldGuide/html/'
rows = []


def add(code, url, title, location, support, limitation, species=('tiger', 'whiteleg'), kind='Tài liệu bệnh học'):
    rows.append(dict(id=code, codes=[code], species=list(species), url=url, title=title,
                     location=location, supports=support, limitation=limitation, kind=kind,
                     content_reviewed=True, reviewed_on='2026-11-30',
                     review_method='Đọc nội dung tại nguồn gốc và đối chiếu mục/trang; không suy từ HTTP 200.',
                     confirms_uploaded_image=False, grants_training_rights=False))


add('WSSV', WOAH+'2.2.09_WSSV.pdf#page=3', 'WOAH Aquatic Manual 2023 · Infection with white spot syndrome virus',
    'Mục 2.3.2–2.3.3, trang PDF 3; tiêu chí xác nhận tại mục 6.',
    'Mô tả đốm trắng trên vỏ và biến đổi đỏ/hồng; cũng nêu đốm trắng có thể do môi trường hoặc vi khuẩn.',
    'Đốm trắng và màu đỏ không đủ xác nhận WSSV; có tôm nhiễm không hiện đốm.')
add('RED_BODY', WOAH+'2.2.09_WSSV.pdf#page=3', 'WOAH Aquatic Manual 2023 · WSSV: biến đổi màu sắc',
    'Mục 2.3.2, trang PDF 3.', 'Đỏ/hồng được mô tả ở đàn có bệnh WSSV.',
    'Chỉ minh chứng một tình huống có đỏ thân, không chứng minh mọi tôm đỏ đều bị WSSV hoặc tạo một bệnh mới.', kind='Đối chiếu dấu hiệu không đặc hiệu')
add('TSV', WOAH+'2.2.08_TS.pdf#page=3', 'WOAH Aquatic Manual 2023 · Infection with Taura syndrome virus',
    'Loài: mục 2.2.1, trang 2; dấu hiệu: mục 2.3.2, trang 3; xét nghiệm: mục 4–6.',
    'Có tôm thẻ trong loài cảm nhiễm; mô tả biểu hiện và cách chẩn đoán TSV.',
    'Chẩn đoán bằng dấu hiệu chỉ mang tính nghi ngờ; màu đuôi không xác nhận tác nhân.', species=('whiteleg',))
add('IMNV', WOAH+'2.2.05_IMN.pdf#page=2', 'WOAH Aquatic Manual 2023 · Infection with infectious myonecrosis virus',
    'Mục 2.2.1, trang 1; mục 2.3.2–2.3.3, trang 2; mục 6, trang 9–10.',
    'Ghi nhận tôm thẻ và mô tả cơ bụng/đuôi trắng đục, hoại tử cơ.',
    'Cơ trắng đục có thể do nguyên nhân khác; không thay thế xét nghiệm IMNV.', species=('whiteleg',))
add('AHPND', WOAH+'2.2.01_AHPND.pdf#page=2', 'WOAH Aquatic Manual 2023 · Acute hepatopancreatic necrosis disease',
    'Loài: mục 2.2.1, trang 1; dấu hiệu/đại thể: mục 2.3.2–2.3.3, trang 2.',
    'Nêu tôm sú và tôm thẻ; mô tả gan tụy nhạt/teo, ruột ít thức ăn và tác nhân mang yếu tố độc lực PirA/PirB.',
    'Không đồng nhất mọi Vibrio, gan tụy nhạt hoặc chết sớm với AHPND; cần mô bệnh học/xét nghiệm phù hợp.')
add('EHP', 'https://www.woah.org/app/uploads/2022/11/a-woah-ehp-disease-card-sept-2025.pdf#page=2',
    'WOAH · Infection with Enterocytozoon hepatopenaei (nội dung ghi cập nhật 30/09/2024)',
    'Loài: mục 3.1, trang 1; quan sát đại thể và mô học: mục 5.2–5.3, trang 2.',
    'Có cả hai loài; dấu hiệu ngoài thường không rõ, có thể chậm lớn; mô tả tổn thương cần kính hiển vi.',
    'Tên tệp có 2025 nhưng ngày trong tài liệu là 30/09/2024. Không suy EHP từ ảnh ngoài hoặc phân trắng đơn lẻ.')
add('IHHNV', 'https://www.woah.org/fileadmin/Home/eng/Health_standards/aahc/current/chapitre_ihhn.pdf#page=1',
    'WOAH Aquatic Animal Health Code 2024 · Infection with IHHNV',
    'Điều 9.5.1–9.5.2, trang PDF 1 (phiên bản ghi trong PDF).',
    'Xác định tác nhân và liệt kê tôm sú, tôm thẻ trong phạm vi loài cảm nhiễm.',
    'Đây là bộ luật về phạm vi loài và kiểm soát bệnh; không phải bằng chứng định vị tổn thương trên ảnh.', kind='Tác nhân và phạm vi loài')
add('YHV1', WOAH+'2.2.10._Yellowhead_genotype1.pdf#page=3', 'WOAH Aquatic Manual 2024 · Infection with yellow head virus genotype 1',
    'Loài: mục 2.2.1, trang 2; dấu hiệu: mục 2.3.2–2.3.3, trang 3; xác nhận: mục 6.',
    'Có tôm sú và tôm thẻ; mô tả vùng đầu ngực nhạt/vàng và cảnh báo dấu hiệu đại thể không đáng tin để định bệnh.',
    'Không thể khẳng định đầu vàng chỉ từ màu đầu hoặc ép nhãn ảnh do người dùng cung cấp.')
add('DIV1', 'https://www.woah.org/fileadmin/Home/eng/Health_standards/aahc/current/chapitre_decapod_iridescent.pdf#page=1',
    'WOAH Aquatic Animal Health Code 2024 · Infection with decapod iridescent virus 1',
    'Điều 9.3.1–9.3.2 và bảng loài, trang PDF 1.', 'Xác định DIV1 và liệt kê Penaeus vannamei trong bảng loài.',
    'Chương này không cung cấp tiêu chí phân loại ảnh; không dùng màu thân để xác nhận DIV1.', species=('whiteleg',), kind='Tác nhân và phạm vi loài')
add('NHP', NACA+'cb001nhp.htm', 'NACA · Aquatic Animal Diseases Significant to Asia–Pacific: Necrotising hepatopancreatitis',
    'Chú thích hai ảnh đầu trang và mục dấu hiệu/chẩn đoán phân biệt.',
    'Ảnh ghi rõ P. vannamei, vùng gốc chân bơi sẫm và gan tụy giảm kích thước; ảnh D. V. Lightner.',
    'Dấu hiệu tương tự có nhiều nguyên nhân; chỉ tài liệu nguồn xác nhận bối cảnh ảnh đó, không xác nhận ảnh tải lên.', species=('whiteleg',), kind='Ảnh và chú thích tại nguồn')
add('VIBRIO', CIBA+'#page=24', 'ICAR-CIBA 2017 · Field guide: Vibriosis', 'Trang PDF 24–25; mục Vibriosis và How is vibriosis diagnosed?',
    'Nêu cả tôm sú/tôm thẻ, các biểu hiện không đặc hiệu và phương pháp kiểm tra vi khuẩn.',
    'Không chọn kháng sinh hoặc liều từ ảnh. Tài liệu lịch sử 2017 không thay quy định thuốc hiện hành.')
add('WFS', CIBA+'#page=20', 'ICAR-CIBA 2017 · Field guide: White faeces syndrome', 'Trang PDF 20, mục White faeces syndrome và Hình 9.',
    'Ghi nhận hai loài, dải phân trắng trên nước và biến đổi ruột; mô tả hội chứng.',
    'Hội chứng không tương đương một tác nhân duy nhất hoặc bằng chứng EHP.')
add('BG', CIBA+'#page=25', 'ICAR-CIBA 2017 · Field guide: Black gill disease', 'Trang PDF 25, mục Black gill disease; Hình 11 ghi P. vannamei.',
    'Mô tả mang nâu/đen và các nguyên nhân sinh học, môi trường; ảnh trong mục là tôm thẻ.',
    'Chỉ đối chiếu dấu hiệu chung khi xem tôm sú; không đổi ảnh tôm thẻ thành tôm sú và không suy tác nhân từ màu mang.', kind='Đối chiếu dấu hiệu không đặc hiệu')
add('RMS', CIBA+'#page=21', 'ICAR-CIBA 2017 · Field guide: Running Mortality Syndrome', 'Trang PDF 21–23, mục RMS và Hình 10a–b.',
    'Mô tả chết mức thấp kéo dài ở ao tôm thẻ, cần thông tin theo thời gian.',
    'Ảnh đơn không thể chứng minh hội chứng chết kéo dài; tài liệu không thiết lập một tác nhân duy nhất.', species=('whiteleg',), kind='Tài liệu về hội chứng')
add('FOULING', CIBA+'#page=26', 'ICAR-CIBA 2017 · Field guide: Protozoan fouling', 'Trang PDF 26, mục Protozoan fouling.',
    'Mô tả sinh vật bám dạng lông trên tôm và ảnh/mô tả kiểm tra bằng kính.',
    'Mảng bám không định danh được sinh vật từ ảnh thường; cần soi mẫu và đánh giá mang/nước.', species=('tiger',))
add('MBV', FAO+'en_gianttigerprawn.htm', 'FAO 2009 · Penaeus monodon (Kongkeo): Diseases and control measures',
    'Bảng Diseases and control measures, hàng Nuclear Polyhedrosis Baculoviroses / MBV.',
    'Mô tả MBV trên tôm sú, giảm ăn/chậm lớn và tổn thương liên quan gan tụy.',
    'Giảm ăn/chậm lớn không đặc hiệu. Nội dung điều trị lịch sử không tự áp dụng làm đơn thuốc.', species=('tiger',))
add('HPV', 'https://www.cefas.co.uk/data-and-publications/registry-of-aquatic-pathology/view-record/?id=865',
    'Cefas Registry of Aquatic Pathology · Record 865: MBV and HPV',
    'Host species; Disease/condition; Significance; Lesion. Hồ sơ ghi ngày 29/10/2007.',
    'Hồ sơ tôm sú, mô gan tụy và thể vùi MBV/HPV; nguồn phân biệt hai tác nhân.',
    'Vi ảnh mô học khác ảnh toàn thân; không suy HPV chỉ từ chậm lớn.', species=('tiger',), kind='Hồ sơ bệnh học và vi ảnh')
for species, name, file in [('tiger', 'Penaeus monodon (Kongkeo)', 'en_gianttigerprawn.htm'), ('whiteleg', 'Penaeus vannamei (Briggs)', 'en_whitelegshrimp.htm')]:
    add('BMN_'+species, FAO+file, 'FAO 2009 · '+name+': BMN',
        'Bảng Diseases and control measures, hàng Baculoviral Midgut Gland Necrosis.',
        'Mô tả bệnh ở ấu trùng/hậu ấu trùng sớm, gan tụy trắng đục và bơi yếu.',
        'Không lấy ảnh tôm trưởng thành làm bằng chứng BMN; không áp dụng hướng dẫn hóa chất lịch sử như đơn thuốc.', species=(species,))
    rows[-1]['codes']=['BMN']

payload = dict(schema_version=1, reviewed_on='2026-11-30',
               policy='Nguồn có thật không bảo đảm dự đoán đúng. Chỉ số mô hình, nhãn nguồn và xác nhận tác nhân là các loại bằng chứng khác nhau.',
               sources=rows)
path=ROOT/'config/reference_evidence.json'
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
print(f'Saved {len(rows)} manually reviewed evidence records: {path}')

