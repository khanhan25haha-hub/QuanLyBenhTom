"""Save credited, open research figures as visual references, not training rows."""

import csv
import hashlib
import re
from pathlib import Path

import requests
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "public_research_figures_2026-11-14"
FIGURES = [
    {
        "pmcid": "PMC4049610",
        "graphic": "pone.0099170.g001.jpg",
        "figure_url_fallback": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/ce92/4049610/85c9428514fa/pone.0099170.g001.jpg",
        "species": "Penaeus vannamei",
        "context": "White feces syndrome (WFS)",
        "visible_signs_vi": "Phân trắng hoặc vàng nhạt nổi trên mặt nước/khay ăn; ruột tôm chứa chất màu trắng hoặc vàng nâu.",
        "evidence": "Chú thích Hình 1 và mục Field signs of white feces syndrome của bài báo.",
        "limitation": "Ảnh ghép nhiều khung, có cả khay ăn và vi ảnh; dấu hiệu WFS không xác định riêng tác nhân gây bệnh.",
    },
    {
        "pmcid": "PMC9967711",
        "graphic": "Vetworld-16-111-g001.jpg",
        "figure_url_fallback": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/ac87/9967711/596ff78493e3/Vetworld-16-111-g001.jpg",
        "species": "Penaeus vannamei",
        "context": "White spot disease / WSSV",
        "visible_signs_vi": "Đuôi tôm ở khung (a) hồng/đỏ; đốm trắng trên vỏ không nhìn rõ ở độ phân giải của hình này.",
        "evidence": "Chú thích Hình 1 xác định tôm thẻ bị bệnh đốm trắng; phần PCR trong hình hỗ trợ xác nhận tác nhân. Bài báo mô tả thêm đốm trắng và đỏ thân ở tôm bệnh.",
        "limitation": "Ảnh ghép tôm, vật mang và kết quả PCR; dấu hiệu đốm trắng không đủ rõ để gán nhãn vùng ảnh từ hình này.",
    },
    {
        "pmcid": "PMC3288001",
        "graphic": "pone.0029961.g001.jpg",
        "figure_url_fallback": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/d619/3288001/7154e9d3d603/pone.0029961.g001.jpg",
        "species": "Penaeus vannamei",
        "context": "Bacterial white tail disease, associated with Vibrio harveyi HLB0905",
        "visible_signs_vi": "Cơ đuôi trắng đục từng vùng hoặc lan rộng; một số con có thân và phần phụ đỏ.",
        "evidence": "Chú thích Hình 1 và nghiên cứu nuôi cấy/thử gây nhiễm trong bài báo.",
        "limitation": "Cơ đuôi trắng cũng có thể do nguyên nhân khác; không suy ra đúng vi khuẩn chỉ bằng ảnh.",
    },
    {
        "pmcid": "PMC12655021",
        "graphic": "microorganisms-13-02631-g006.jpg",
        "figure_url_fallback": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/e0dd/12655021/98adc43bfd28/microorganisms-13-02631-g006.jpg",
        "species": "Penaeus monodon",
        "context": "White spot disease / WSSV in black tiger shrimp",
        "visible_signs_vi": "Các điểm sáng/trắng nhỏ trên vỏ tôm sú, rõ hơn ở vùng đầu trong khung (a); phần đuôi khó quan sát ở ảnh thu nhỏ.",
        "evidence": "Chú thích Hình 6 của bài báo ghi ảnh gốc của tác giả, xác định tôm sú nhiễm WSSV và mô tả đốm trắng ở đầu/đuôi.",
        "limitation": "Ảnh ghép một ảnh tôm và một vi ảnh mô học; đốm trắng không tự chứng minh tác nhân trên ảnh mới.",
    },
    {
        "pmcid": "PMC7558154",
        "graphic": "pathogens-09-00741-g001.jpg",
        "figure_url_fallback": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/a9a7/7558154/3523c8a2cab8/pathogens-09-00741-g001.jpg",
        "species": "Penaeus vannamei (post-larvae)",
        "context": "Translucent post-larvae disease (TPD)",
        "visible_signs_vi": "Hậu ấu trùng trong suốt/bạc màu; gan tụy và ống tiêu hóa nhợt hoặc mất màu.",
        "evidence": "Chú thích Hình 1 và phần mô tả dấu hiệu lâm sàng của bài báo.",
        "limitation": "Chỉ là hậu ấu trùng, ảnh ghép nhiều khung; không phù hợp để train bộ phân loại ảnh tôm trưởng thành.",
    },
]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "ShrimpThesisResearch/1.0 (academic provenance audit)"})
    rows = []
    for item in FIGURES:
        pmcid, graphic = item["pmcid"], item["graphic"]
        article_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
        html_response = session.get(article_url, timeout=45)
        html_response.raise_for_status()
        xml_response = session.get(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", timeout=45
        )
        xml_response.raise_for_status()
        xml = xml_response.text.lower()
        if "creativecommons.org/licenses/by/4.0" not in xml:
            raise ValueError(f"CC BY 4.0 not confirmed for {pmcid}")
        matches = re.findall(
            r'https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^"<> ]*/' + re.escape(graphic),
            html_response.text,
            flags=re.I,
        )
        if not matches and not item.get("figure_url_fallback"):
            raise ValueError(f"Figure URL missing for {pmcid} {graphic}")
        image_url = matches[0] if matches else item["figure_url_fallback"]
        image_response = session.get(image_url, timeout=45)
        image_response.raise_for_status()
        if not image_response.headers.get("Content-Type", "").lower().startswith("image/"):
            raise ValueError(f"Not an image: {image_url}")
        filename = f"{pmcid}_{graphic}"
        path = DEST / filename
        content = image_response.content
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Existing figure changed: {path}")
        path.write_bytes(content)
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        rows.append({
            "file": filename,
            "pmcid": pmcid,
            "article_url": article_url,
            "figure_url": image_url,
            "figure_name": graphic,
            "license": "CC BY 4.0 (article)",
            "species": item["species"],
            "disease_context": item["context"],
            "visible_signs_vi": item["visible_signs_vi"],
            "evidence": item["evidence"],
            "limitation": item["limitation"],
            "use_for_training": "no",
            "reason_not_training": "Composite research figure; panels and specimen are not independent image-level training labels.",
            "width": width,
            "height": height,
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        })
        print(f"{filename}: {width}x{height}, {len(content)} bytes")
    with (DEST / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} research figures and manifest to {DEST}")


if __name__ == "__main__":
    main()
