"""Transport/image-integrity audit; clinical review is a separate manual record."""
import concurrent.futures
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from urllib.parse import urldefrag

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.reference_evidence import evidence_manifest
from shrimp_ml.action_guidance import SOURCES
import requests

OUT=ROOT/'reports/kiem_toan_tai_lieu_2026-11-30'
OUT.mkdir(exist_ok=True)
ANNOTATIONS=ROOT/'data/raw/reference_library_2026-11-26/annotations.json'

# Only the figure caption/context was reviewed. Manual point marks are NOT
# expert-validated lesion annotations and these images are NOT training samples.
PHOTO_SOURCES={
 'PMC9967711': ('https://www.veterinaryworld.org/Vol.16/January-2023/13.pdf#page=2', 'Yaemkasem et al. 2023 · Figure 1a / DOI 10.14202/vetworld.2023.111-117', ['whiteleg'], ['WSSV','RED_BODY'], 'Ô a là tôm thẻ; b là vật mang, c là PCR. Chỉ màu đỏ là dấu hiệu, không phải mask WSSV.'),
 'PMC4049610': ('https://pmc.ncbi.nlm.nih.gov/articles/PMC4049610/#pone-0099170-g001', 'Sriurairatana et al. 2014 · Figure 1', ['whiteleg'], ['WFS'], 'Ô a–b là phân trắng, c–d là ruột; cùng một hình ghép, không phải nhiều mẫu độc lập.'),
 'PMC3288001': ('https://pmc.ncbi.nlm.nih.gov/articles/PMC3288001/#pone-0029961-g001', 'PLOS ONE 2012 · Figure 1: Bacterial White Tail Disease', ['whiteleg'], ['VIBRIO'], 'Bài gốc mô tả V. harveyi HLB0905, cơ trắng đục; không phải ảnh IMNV.'),
 'PMC10705197': ('https://pmc.ncbi.nlm.nih.gov/articles/PMC10705197/#animals-13-03661-f001', 'Cao et al. 2023 · Figure 1', ['whiteleg'], ['EHP'], 'Vi ảnh gan tụy: A đối chứng, B–E phơi nhiễm EHP; có PCR ở phần kết quả. Không phải ảnh ngoài thân.'),
 'PMC11239581': ('https://pmc.ncbi.nlm.nih.gov/articles/PMC11239581/#fig2', 'Heliyon 2024 · Figure 2 / DOI 10.1016/j.heliyon.2024.e33034', ['whiteleg'], ['AHPND'], 'Vi ảnh; chú thích hình phân biệt đối chứng A–B/I–J và tổn thương C–D/K–L. Phần thân bài và chú thích có cách gọi ô khác nhau; dùng chú thích hình, không tự coi điểm đánh dấu là mask chuẩn.'),
 'PMC7485339': ('https://pmc.ncbi.nlm.nih.gov/articles/PMC7485339/#F1', 'Liao et al. 2020 · Figure 1', ['whiteleg'], ['DIV1'], 'A–B là biểu hiện tôm thẻ nhiễm DIV1; C–D là xét nghiệm. Dấu hiệu ngoài không đặc hiệu.'),
 'PMC12655021': ('https://www.mdpi.com/2076-2607/13/11/2631#fig_body_display_microorganisms-13-02631-f006', 'Escobedo-Bonilla et al. 2025 · Figure 6a', ['tiger'], ['WSSV'], 'Chú thích nhà xuất bản ghi rõ P. monodon ở ô a; ô b là mô học. PMC có chặn tự động trong lần đọc, đã đọc bản nhà xuất bản.'),
 'cv045im.htm': ('https://library.enaca.org/Health/FieldGuide/html/cv045im.htm', 'NACA · Infectious myonecrosis / ảnh D. V. Lightner', ['whiteleg'], ['IMNV'], 'Chú thích nêu P. vannamei và cơ bụng trắng đục; không xác nhận ảnh người dùng.'),
 'cb001nhp.htm': ('https://library.enaca.org/Health/FieldGuide/html/cb001nhp.htm', 'NACA · Necrotising hepatopancreatitis / ảnh D. V. Lightner', ['whiteleg'], ['NHP'], 'Hai ảnh mô tả gốc chân bơi sẫm và gan tụy giảm kích thước ở tôm thẻ.'),
 'cv025tau.htm': ('https://library.enaca.org/Health/FieldGuide/html/cv025tau.htm', 'NACA · Taura syndrome / ảnh D. V. Lightner', ['whiteleg'], ['TSV'], 'Chú thích có tôm thẻ, đuôi đỏ và thân sẫm theo giai đoạn; không tự xác nhận TSV từ màu đỏ.'),
 'yellow-head-disease/fact-sheet': ('https://inspection.canada.ca/en/animal-health/aquatic-animals/diseases/reportable-diseases/yellow-head-disease/fact-sheet?wbdisable=true', 'CFIA · Yellow Head Disease: ảnh AGDAFF-NACA / D. V. Lightner', ['tiger'], ['YHV1'], 'Chú thích tôm sú nhiễm bên trái, bình thường bên phải; không gán cả hình ghép thành một nhãn đơn.'),
 'view-record/?id=865': ('https://www.cefas.co.uk/data-and-publications/registry-of-aquatic-pathology/view-record/?id=865', 'Cefas · Registry of Aquatic Pathology: Record 865', ['tiger'], ['MBV','HPV'], 'Hồ sơ đồng nhiễm MBV/HPV; chưa xác minh từng cấu trúc trên vi ảnh thuộc virus nào.'),
}


def check_transport(url):
    result={'url':url,'checked_at':datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(), 'content_review_not_inferred_from_http':True}
    try:
        with requests.get(url,timeout=(8,20),stream=True,headers={'User-Agent':'ShrimpThesisReferenceAudit/1.0'}) as response:
            body=bytearray()
            complete=True
            for chunk in response.iter_content(65536):
                body.extend(chunk)
                if len(body)>2*1024*1024:
                    complete=False
                    break
            prefix=body[:65536].decode('utf8',errors='replace')
            challenge=any(x in prefix.lower() for x in ('just a moment','checking your browser','cf-chl-','enable javascript and cookies to continue'))
            title=re.search(r'<title[^>]*>(.*?)</title>',prefix,re.I|re.S)
            result.update(http_status=response.status_code, final_url=response.url, content_type=response.headers.get('Content-Type',''),
                          received_bytes=len(body), complete_response=complete, sha256_received_bytes=hashlib.sha256(body).hexdigest(),
                          html_title=html.unescape(re.sub('<[^>]*>','',title.group(1))).strip() if title else None,
                          automated_challenge=challenge, transport_status='Đọc được phản hồi' if response.ok and not challenge else 'Bị chặn hoặc phản hồi lỗi')
    except requests.RequestException as error:
        result.update(transport_status='Không tải được trong lần kiểm tra',error=type(error).__name__+': '+str(error)[:350])
    return result


def main():
    annotations=json.loads(ANNOTATIONS.read_text(encoding='utf8'))
    image_sources={}
    old=ROOT/'data/raw/public_research_figures_2026-11-14'
    with (old/'manifest.csv').open(encoding='utf-8-sig',newline='') as handle:
        for row in csv.DictReader(handle):image_sources[str((old/row['file']).relative_to(ROOT)).replace('\\','/')]=row['figure_url']
    lib=ROOT/'data/raw/reference_library_2026-11-24'
    for row in json.loads((lib/'images.json').read_text(encoding='utf8')):
        image_sources[str((lib/row['file']).relative_to(ROOT)).replace('\\','/')]=row['image_url']
    lib=ANNOTATIONS.parent
    for row in json.loads((lib/'downloads.json').read_text(encoding='utf8')):
        image_sources[str((lib/row['file']).relative_to(ROOT)).replace('\\','/')]=row['url']
    image_sources['data/raw/reference_library_2026-11-26/tau1.jpg']='https://library.enaca.org/Health/FieldGuide/images/tau1.jpg'
    image_sources['data/raw/reference_library_2026-11-26/tau2.jpg']='https://library.enaca.org/Health/FieldGuide/images/tau2.jpg'
    # Original image links are present in the archived authority HTML.
    cefas=(lib/'mbv.html').read_text(encoding='utf8')
    from urllib.parse import urljoin
    for name in ('865a','865b'):
        match=re.search(r'href=["\']([^"\']*'+name+r'\.(?:jpg|jpeg))["\']',cefas,re.I)
        if match:image_sources['data/raw/reference_library_2026-11-26/'+name+'.jpg']=urljoin('https://www.cefas.co.uk',html.unescape(match.group(1)))
    # Checked links 61/62 of the live Cefas record 865 (2026-11-30).
    for name in ('865a','865b'):
        image_sources['data/raw/reference_library_2026-11-26/'+name+'.jpg']='https://www.cefas.co.uk/images/rapimages/'+name+'.jpg'
    binary_urls={image_sources[p['file']] for p in annotations if p['file'] in image_sources}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        binary_checks={r['url']:r for r in pool.map(check_transport,sorted(binary_urls))}
    photos=[]
    for item in annotations:
        match=next((v for key,v in PHOTO_SOURCES.items() if key in item['url']), None)
        valid=bool(match and item['species'] in match[2] and item['code'] in match[3])
        actual=hashlib.sha256((ROOT/item['file']).read_bytes()).hexdigest()
        binary_url=image_sources.get(item['file'])
        binary=binary_checks.get(binary_url,{})
        binary_matches=bool(binary.get('http_status')==200 and binary.get('complete_response') and binary.get('sha256_received_bytes')==actual)
        photos.append(dict(file=item['file'],sha256=item['sha256'],actual_sha256=actual,hash_matches=actual==item['sha256'],
                           image_source_url=binary_url,live_image_bytes_match=binary_matches,
                           live_image_status=binary.get('transport_status','Chưa tìm thấy URL ảnh gốc'),
                           code=item['code'],species=item['species'],original_url=item['url'],content_reviewed=valid,
                           reviewed_url=match[0] if match else None,title=match[1] if match else None,
                           scope=match[4] if match else 'Chưa đọc được nguồn',reviewed_on='2026-11-30',
                           point_annotations_expert_validated=False,use_for_training=False))
    manifest=dict(reviewed_on='2026-11-30',photos=photos)
    (ROOT/'config/photo_reference_evidence.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    urls={urldefrag(s['url'])[0] for s in evidence_manifest()['sources']}
    urls.update(urldefrag(p['reviewed_url'])[0] for p in photos if p['reviewed_url'])
    urls.update(s['url'] for s in SOURCES.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(check_transport,sorted(urls)))
    payload=dict(checked_on='2026-11-30',transport_checks=results,manual_evidence_records=len(evidence_manifest()['sources']),
                 photo_views=len(photos),unique_photo_files=len({p['file'] for p in photos}),
                 photo_hashes_pass=all(p['hash_matches'] for p in photos),live_image_byte_matches=sum(p['live_image_bytes_match'] for p in photos),
                 policy='HTTP 200 không chứng minh đúng bệnh. Đã đối chiếu nội dung là trạng thái rà nguồn, không phải kiểm định lâm sàng mô hình.')
    (OUT/'KIỂM TOÁN NGUỒN.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'ĐỐI CHIẾU TỆP ẢNH GỐC.json').write_text(json.dumps(list(binary_checks.values()),ensure_ascii=False,indent=2),encoding='utf8')
    e=html.escape
    body=''.join('<tr><td>'+e(', '.join(r['codes']))+'</td><td><a href="'+e(r['url'],quote=True)+'">'+e(r['title'])+'</a></td><td>'+e(r['location'])+'</td><td>'+e(r['supports'])+'</td><td>'+e(r['limitation'])+'</td></tr>' for r in evidence_manifest()['sources'])
    transport=''.join('<tr><td><a href="'+e(r['url'],quote=True)+'">'+e(r['url'])+'</a></td><td>'+e(str(r.get('http_status','—')))+'</td><td>'+e(r['transport_status'])+'</td></tr>' for r in results)
    report='<!doctype html><meta charset="utf-8"><title>Kiểm toán nguồn bệnh tôm</title><style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:15px;color:#163440}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd8dd;padding:12px;text-align:left;vertical-align:top}a{color:#066879}h1,h2{color:#084e5a}</style><h1>Kiểm toán nguồn bệnh tôm · 30/11/2026</h1><p>'+e(payload['policy'])+'</p><p>19 hồ sơ đối chiếu bệnh học; 21 góc xem ảnh, '+str(payload['unique_photo_files'])+' tệp ảnh gốc. Không thêm lớp bệnh hoặc huấn luyện mới trong bước kiểm toán.</p><h2>Nội dung được đối chiếu</h2><table><tr><th>Mã</th><th>Tài liệu gốc</th><th>Mục / trang</th><th>Minh chứng</th><th>Giới hạn</th></tr>'+body+'</table><h2>Khả năng truy cập bằng HTTP</h2><p>Phản hồi lỗi hoặc chống tự động không đồng nghĩa tài liệu không tồn tại. Không tự đánh dấu kiểm chứng nội dung bằng mã HTTP.</p><table>'+transport+'</table><h2>Ảnh minh họa</h2><p>'+str(sum(p['content_reviewed'] for p in photos))+'/'+str(len(photos))+' góc xem có chú thích nguồn đã đối chiếu. Hash tệp: '+str(payload['photo_hashes_pass'])+'. Đối chiếu byte tải lại từ nguồn: '+str(payload['live_image_byte_matches'])+'/'+str(len(photos))+' góc xem. Các chấm chú thích thủ công chưa được chuyên gia xác thực; không phải mask tổn thương và không phải dữ liệu huấn luyện mới.</p>'
    (OUT/'BÁO CÁO KIỂM TOÁN NGUỒN.html').write_text(report,encoding='utf8')
    print(json.dumps({k:v for k,v in payload.items() if k!='transport_checks'},ensure_ascii=False))
    print('HTTP responses:',{str(code):sum(r.get('http_status')==code for r in results) for code in {r.get('http_status') for r in results}})


if __name__=='__main__':main()
