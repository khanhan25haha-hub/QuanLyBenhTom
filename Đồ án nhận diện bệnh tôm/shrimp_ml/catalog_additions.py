"""Species-specific additions reviewed against primary references on 2026-11-26.
Reference entries only: never used to extend model classes or training labels.
"""
CIBA = "https://www.ciba.res.in/wp-content/uploads/2019/04/2017-Field-guide-for-diagnosis-prevention-and-control-of-diseases-of-shrimp-and-finfish-in-brackishwater-aquaculture.pdf"
FAO_TIGER = "https://www.fao.org/fishery/docs/DOCUMENT/aquaculture/CulturedSpecies/file/en/en_gianttigerprawn.htm"
FAO_WHITELEG = "https://www.fao.org/fishery/docs/DOCUMENT/aquaculture/CulturedSpecies/file/en/en_whitelegshrimp.htm"
CEFAS = "https://www.cefas.co.uk/data-and-publications/registry-of-aquatic-pathology/view-record/?id=865"
IHHNV = "https://www.woah.org/fileadmin/Home/eng/Health_standards/aahc/2009/en_chapitre_1.9.2.htm"


def entry(code, name, group, watch, url, source, confirm):
    return dict(code=code, name=name, group=group, watch=watch, url=url, source=source,
                confirm=confirm, candidate_label=False, label=None, reviewed_on="2026-11-26")


def vibrio():
    return entry("VIBRIO", "Bệnh do vi khuẩn Vibrio", "Vi khuẩn",
                 "Giảm ăn, yếu, có thể đỏ thân; dấu hiệu không đặc hiệu.", CIBA + "#page=24", "ICAR-CIBA · Vibrio, trang 24–25",
                 "Kiểm tra vi khuẩn tại phòng xét nghiệm.")


def wfs():
    return entry("WFS", "Hội chứng phân trắng", "Hội chứng đa nguyên nhân",
                 "Dải phân trắng nổi; phân trắng không đồng nghĩa EHP.", CIBA + "#page=20", "ICAR-CIBA · Phân trắng, trang 20",
                 "Kiểm tra ruột, gan tụy và môi trường.")


def bmn(url, species):
    return entry("BMN", "Hoại tử tuyến ruột giữa do baculovirus", "Virus",
                 "Ở ấu trùng/hậu ấu trùng sớm: vùng gan tụy trắng đục, bơi yếu.", url, "FAO · Hồ sơ " + species + ": BMN",
                 "Kiểm tra mô và tác nhân tại phòng xét nghiệm.")


WHITELEG_ADDITIONS = [
    vibrio(), wfs(), bmn(FAO_WHITELEG, "Penaeus vannamei"),
    entry("BG", "Dấu hiệu đen mang", "Nhóm dấu hiệu",
          "Mang nâu/đen; có nhiều nguyên nhân sinh học và môi trường.", CIBA + "#page=25", "ICAR-CIBA · Đen mang, trang 25",
          "Kiểm tra mang và chất lượng nước."),
    entry("RMS", "Hội chứng chết rải rác kéo dài", "Hội chứng chưa rõ nguyên nhân",
          "Chết kéo dài; không phải tên một tác nhân xác định.", CIBA + "#page=21", "ICAR-CIBA · RMS, trang 21–23",
          "Ghi số chết mỗi ngày; kiểm tra chuyên môn."),
]

TIGER_ADDITIONS = [
    entry("MBV", "Bệnh do Monodon baculovirus", "Virus",
          "Giảm ăn và chậm lớn; cần phân biệt các nguyên nhân khác.", FAO_TIGER, "FAO · Penaeus monodon: MBV",
          "Kiểm tra mô gan tụy và xét nghiệm tác nhân."),
    entry("HPV", "Bệnh gan tụy do parvovirus", "Virus",
          "Có thể chậm lớn; ảnh toàn thân không xác nhận HPV.", CEFAS, "Cefas · Hồ sơ bệnh MBV/HPV trên tôm sú",
          "Phòng xét nghiệm kiểm tra mô và tác nhân."),
    entry("IHHNV", "Nhiễm virus hoại tử dưới vỏ và cơ quan tạo máu", "Virus",
          "Tôm sú có thể mang virus mà không có dấu hiệu rõ.", IHHNV, "WOAH · IHHNV: loài cảm nhiễm, tôm sú và tôm thẻ",
          "Xét nghiệm theo hướng dẫn phòng xét nghiệm; không kết luận từ ảnh."),
    bmn(FAO_TIGER, "Penaeus monodon"), vibrio(), wfs(),
    entry("FOULING", "Bám bẩn do động vật nguyên sinh", "Ký sinh / sinh vật bám",
          "Mảng bám dạng lông trên bề mặt hoặc mang.", CIBA + "#page=26", "ICAR-CIBA · Bám nguyên sinh, ảnh tôm sú, trang 26",
          "Soi mẫu bám và kiểm tra mang."),
]
# Additional reference entries, separate from supervised labels.
TIGER_ADDITIONS.append(dict(entry('SOFT', 'Hội chứng mềm vỏ kéo dài', 'Hội chứng', 'Vỏ mỏng, mềm kéo dài, có thể nhăn và sẫm. Phân biệt với vỏ mềm ngay sau khi lột.', 'https://repository.seafdec.org.ph/bitstream/handle/10862/1504/aem16.pdf?sequence=1#page=30', 'SEAFDEC · Diseases of penaeid shrimps in the Philippines', 'Cần biết thời điểm lột và thời gian vỏ mềm.'), reviewed_on='2026-12-25'))
TIGER_ADDITIONS.append(dict(entry('EROSION', 'Bệnh ăn mòn vỏ và phần phụ', 'Vi khuẩn', 'Tìm vết nâu đen, lõm hoặc ăn mòn ở vỏ, chân và chỗ bị thương.', 'https://repository.seafdec.org.ph/bitstream/handle/10862/1504/aem16.pdf?sequence=1#page=16', 'SEAFDEC · Diseases of penaeid shrimps in the Philippines', 'Vết sẫm trên vỏ chưa xác định được loại vi khuẩn.'), reviewed_on='2026-12-25'))
TIGER_ADDITIONS.append(dict(entry('LUM', 'Bệnh phát sáng ở ấu trùng', 'Vi khuẩn', 'Ấu trùng nhiễm nặng có thể phát sáng xanh liên tục trong bóng tối.', 'https://repository.seafdec.org.ph/bitstream/handle/10862/1510/aem16-2ndEd.pdf#page=24', 'SEAFDEC · Diseases of penaeid shrimps, ấn bản 2', 'Ảnh chụp ban ngày không đánh giá được hiện tượng phát sáng.'), reviewed_on='2026-12-25'))
WHITELEG_ADDITIONS.append(dict(entry('TPD', 'Bệnh hậu ấu trùng trong suốt', 'Vi khuẩn', 'Hậu ấu trùng có thân trong, gan tụy nhạt hoặc mất màu và đường tiêu hóa trống.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12435696/', 'Nghiên cứu TPD trên Penaeus vannamei · PMC12435696', 'Dấu hiệu trên hậu ấu trùng không dùng để suy diễn cho tôm lớn.'), reviewed_on='2026-12-25'))
WHITELEG_ADDITIONS.append(dict(entry('VCMD', 'Bệnh chết ẩn do nodavirus (CMNV)', 'Virus', 'Theo dõi tôm chết dưới đáy, chậm lớn và cơ bụng trắng đục ở một số con.', 'https://enaca.org/enclosure/?id=1108#page=1', 'NACA · Viral covert mortality disease', 'Cơ trắng đục cũng có thể xuất hiện trong bệnh khác.'), reviewed_on='2026-12-25'))
TIGER_ADDITIONS.append(dict(entry('FUS', 'Bệnh do nấm Fusarium', 'Nấm', 'Mang sẫm đen là dấu hiệu cần đối chiếu với bệnh do nấm Fusarium.', 'https://www.sciencedirect.com/science/chapter/edited-volume/abs/pii/B9780323954341000425', 'Shrimp Fusarium disease · ScienceDirect', 'Đen mang có nhiều nguyên nhân. Không xác định nấm chỉ từ màu mang.'), reviewed_on='2026-12-25'))
WHITELEG_ADDITIONS.append(dict(entry('FUS', 'Bệnh do nấm Fusarium', 'Nấm', 'Mang sẫm đen là dấu hiệu cần đối chiếu với bệnh do nấm Fusarium.', 'https://www.sciencedirect.com/science/chapter/edited-volume/abs/pii/B9780323954341000425', 'Shrimp Fusarium disease · ScienceDirect', 'Đen mang có nhiều nguyên nhân. Không xác định nấm chỉ từ màu mang.'), reviewed_on='2026-12-25'))
