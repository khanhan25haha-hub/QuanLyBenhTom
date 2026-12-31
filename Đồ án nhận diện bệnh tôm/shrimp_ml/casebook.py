"""Local, auditable observation records for the Streamlit demo."""

import base64
import hashlib
import html
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image

from .paths import REPORT_ROOT
from .presentation import LABELS, VISUAL_CHECKS, label_name
from .action_guidance import get_action_guidance, guidance_html


CASE_ROOT = REPORT_ROOT / "casebook"
REVIEW_STATUSES = (
    "Chưa rà soát",
    "Đã đối chiếu ảnh",
    "Đề nghị xét nghiệm",
    "Đã chuyển chuyên gia",
)
_CASE_ID = re.compile(r"[0-9a-f]{32}\Z")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_preview(image: Image.Image, path: Path) -> None:
    preview = image.convert("RGB").copy()
    preview.thumbnail((1024, 1024))
    preview.save(path, format="JPEG", quality=88, optimize=True)


def _image_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _render_report(record: dict, case_dir: Path) -> str:
    esc = lambda value: html.escape(str(value if value is not None else ""), quote=True)
    image = _image_data_uri(case_dir / record["original_image"])
    overlay = _image_data_uri(case_dir / record["overlay_image"]) if record["overlay_image"] else ""
    photos = f'<figure><img src="{image}" alt="Ảnh tôm đã lưu"><figcaption>Ảnh đầu vào đã thu nhỏ</figcaption></figure>'
    if overlay:
        photos += f'<figure><img src="{overlay}" alt="Bản đồ ảnh hưởng"><figcaption>Bản đồ ảnh hưởng của mô hình</figcaption></figure>'
    score_rows = "".join(
        f"<tr><td>{esc(item['display_name'])}</td><td>{item['score']:.2%}</td></tr>"
        for item in record["probabilities"]
    )
    accuracy = (f"{record['test_accuracy']:.2%}" if record["test_accuracy"] is not None else "Chưa có báo cáo")
    guidance = guidance_html(record.get("action_guidance") or get_action_guidance(record["prediction"]))
    return f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Phiếu quan sát {esc(record['case_id'][:8])}</title>
<style>
@page {{ size: A4; margin: 18mm; }}
* {{ box-sizing: border-box; }} body {{ font: 14px/1.5 'Segoe UI', Arial, sans-serif; color: #17323b; max-width: 920px; margin: 28px auto; padding: 0 22px; }}
header {{ border-bottom: 4px solid #168d84; padding-bottom: 15px; margin-bottom: 22px; }}
header small {{ color: #168d84; font-weight: 700; letter-spacing: .1em; }} h1 {{ font-size: 27px; line-height: 1.2; margin: 8px 0; }}
h2 {{ color: #0c6463; font-size: 18px; margin: 25px 0 9px; }} .meta {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px 24px; }}
.meta div, .box {{ border: 1px solid #c7d9d8; border-radius: 8px; padding: 9px 12px; background: #f5fbfa; }}
.label {{ display: block; color: #537078; font-size: 12px; }} strong {{ color: #133c44; }}
.result {{ border-left: 5px solid #168d84; background: #eaf6f3; padding: 12px 15px; border-radius: 7px; }}
.photos {{ display: flex; gap: 15px; align-items: flex-start; }} figure {{ margin: 0; flex: 1; }} img {{ display: block; max-width: 100%; max-height: 270px; object-fit: contain; border: 1px solid #cadad9; border-radius: 7px; }}
figcaption {{ color: #537078; font-size: 12px; margin-top: 5px; }} table {{ width: 100%; border-collapse: collapse; }} th, td {{ padding: 8px; border-bottom: 1px solid #d7e4e3; text-align: left; }}
.caution {{ background: #fff4e8; border: 1px solid #e9bb91; padding: 11px 13px; border-radius: 7px; }}
.small {{ font-size: 12px; color: #537078; word-break: break-all; }} @media print {{ body {{ margin: 0; padding: 0; }} .photos, .box, .result {{ break-inside: avoid; }} }}
</style></head><body>
<header><small>ĐỒ ÁN 2 · HỒ SƠ QUAN SÁT</small><h1>Phiếu phân tích ảnh tôm</h1><div>Mã hồ sơ: <strong>{esc(record['case_id'])}</strong> · Tạo lúc {esc(record['created_at'])}</div></header>
<div class="meta">
<div><span class="label">Mã ao</span><strong>{esc(record['pond_code'])}</strong></div><div><span class="label">Mã mẫu</span><strong>{esc(record['sample_code'])}</strong></div>
<div><span class="label">Loài do người dùng khai báo</span><strong>{esc(record['species_recorded'])}</strong></div><div><span class="label">Trạng thái rà soát</span><strong>{esc(record['review_status'])}</strong></div>
</div>
<h2>Kết quả mô hình</h2><div class="result"><strong>{esc(record['prediction_name'])}</strong><br>Điểm mô hình: {record['confidence']:.2%} · Độ đúng trên tập test của mô hình: {accuracy}</div>
<p>{esc(record['label_explanation'])}</p><div class="box"><strong>Điểm cần đối chiếu trên ảnh:</strong> {esc(record['visual_check'])}</div>
<h2>Ảnh và bản đồ ảnh hưởng</h2><div class="photos">{photos}</div>
<p class="small">Vùng đỏ/vàng chỉ vùng ảnh ảnh hưởng tương đối mạnh đến điểm mô hình; không xác định vị trí bệnh hoặc chứng minh nhãn đúng.</p>
<h2>Điểm theo nhóm đã học</h2><table><thead><tr><th>Nhóm</th><th>Điểm mô hình</th></tr></thead><tbody>{score_rows}</tbody></table>
<h2>Thông tin tái lập</h2><div class="meta">
<div><span class="label">Bộ dữ liệu</span>{esc(record['dataset_name'])}</div><div><span class="label">Mô hình · phiên bản</span>{esc(record['model_name'])} · {esc(record['revision'])}</div>
<div><span class="label">Chất lượng ảnh</span>{esc(record['image_quality']['status'])}</div><div><span class="label">Kích thước ảnh</span>{record['image_quality']['width']} × {record['image_quality']['height']} px</div>
</div>
<p class="small">SHA-256 ảnh: {esc(record['image_sha256'])}<br>SHA-256 checkpoint: {esc(record['checkpoint_sha256'])}<br>Nguồn bộ dữ liệu: {esc(record['dataset_source_url'])}</p>
{guidance}
<h2>Ghi chú quan sát và rà soát</h2><p>{esc(record['observation_note']) or 'Chưa có ghi chú.'}</p><p>{esc(record['review_note']) or 'Chưa có ghi chú rà soát.'}</p>
<p class="caution">Phiếu này hỗ trợ sàng lọc dấu hiệu trong ảnh. Điểm phần trăm là điểm của mô hình giữa các nhãn đã học, không phải xác suất mắc bệnh được xác nhận. Cần đối chiếu chuyên môn và xét nghiệm phù hợp khi nghi bệnh.</p>
</body></html>"""


def save_case(
    *, image: Image.Image, overlay: Image.Image | None, image_name: str, image_sha256: str,
    result: dict, dataset_id: str, dataset_name: str, dataset_source_url: str,
    model_id: str, model_name: str, revision: str, checkpoint_path: Path,
    image_quality: dict, pond_code: str, sample_code: str, species_recorded: str,
    observation_note: str = "", root: Path = CASE_ROOT,
    lookup_id: str | None = None, save_mode: str = "manual",
) -> dict:
    pond_code, sample_code = pond_code.strip(), sample_code.strip()
    observation_note = observation_note.strip()
    if not pond_code or not sample_code or len(pond_code) > 60 or len(sample_code) > 60:
        raise ValueError("Mã ao và mã mẫu phải có từ 1 đến 60 ký tự.")
    if len(observation_note) > 2000:
        raise ValueError("Ghi chú không được vượt 2.000 ký tự.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    case_id = uuid.uuid4().hex
    case_dir = root / case_id
    case_dir.mkdir(parents=True, exist_ok=False)
    _save_preview(image, case_dir / "original.jpg")
    if overlay is not None:
        _save_preview(overlay, case_dir / "overlay.jpg")
    raw_label = str(result["prediction"])
    record = {
        "case_id": case_id, "created_at": _now(), "pond_code": pond_code,
        "lookup_id": lookup_id, "save_mode": save_mode,
        "sample_code": sample_code, "species_recorded": species_recorded,
        "dataset_id": dataset_id, "dataset_name": dataset_name,
        "dataset_source_url": dataset_source_url, "model_id": model_id,
        "model_name": model_name, "revision": revision,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "image_name": Path(image_name).name, "image_sha256": image_sha256,
        "image_quality": image_quality, "prediction": raw_label,
        "action_guidance": get_action_guidance(raw_label),
        "prediction_name": label_name(raw_label), "confidence": float(result["confidence"]),
        "test_accuracy": float(result["test_accuracy"]) if result.get("test_accuracy") is not None else None,
        "probabilities": [
            {"label": str(label), "display_name": label_name(label), "score": float(score)}
            for label, score in result["probabilities"]
        ],
        "label_explanation": LABELS.get(raw_label, (raw_label, ""))[1],
        "visual_check": VISUAL_CHECKS.get(raw_label, "Quan sát ảnh gốc và đối chiếu chuyên môn."),
        "heatmap_method": result.get("heatmap_method"),
        "heatmap_focus": result.get("heatmap_focus"),
        "review_status": REVIEW_STATUSES[0], "review_note": "", "review_history": [],
        "observation_note": observation_note, "original_image": "original.jpg",
        "overlay_image": "overlay.jpg" if overlay is not None else None,
    }
    (case_dir / "case.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (case_dir / "report.html").write_text(_render_report(record, case_dir), encoding="utf-8")
    return record


def update_observation(case_id: str, *, pond_code: str, sample_code: str,
                       species_recorded: str, observation_note: str,
                       root: Path = CASE_ROOT) -> dict:
    """Complete the metadata of an automatically saved case without duplicating it."""
    if not _CASE_ID.fullmatch(case_id):
        raise ValueError("Mã hồ sơ không hợp lệ.")
    pond_code, sample_code, observation_note = pond_code.strip(), sample_code.strip(), observation_note.strip()
    if not pond_code or not sample_code or max(len(pond_code), len(sample_code)) > 60:
        raise ValueError("Mã ao và mã mẫu phải có từ 1 đến 60 ký tự.")
    if len(observation_note) > 2000:
        raise ValueError("Ghi chú không được vượt 2.000 ký tự.")
    folder = root / case_id
    path = folder / "case.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["case_id"] != case_id:
        raise ValueError("Nội dung hồ sơ không khớp mã thư mục.")
    record.update(pond_code=pond_code, sample_code=sample_code,
                  species_recorded=species_recorded, observation_note=observation_note,
                  observation_updated_at=_now())
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    (folder / "report.html").write_text(_render_report(record, folder), encoding="utf-8")
    return record


def list_cases(root: Path = CASE_ROOT) -> list[dict]:
    records = []
    if root.is_dir():
        for path in root.glob("*/case.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("case_id") == path.parent.name:
                    records.append(record)
            except (OSError, ValueError):
                continue
    return sorted(records, key=lambda item: item["created_at"], reverse=True)


def delete_cases(case_ids: list[str], root: Path = CASE_ROOT) -> dict:
    """Delete only validated, flat case folders immediately inside the case root.

    Validate the complete selection before deleting anything. Refuse junctions,
    symlinks and unexpected directories rather than following them on Windows.
    Return per-case failures so the UI can report partial filesystem failures.
    """
    ids = list(dict.fromkeys(case_ids))
    if any(not isinstance(case_id, str) or not _CASE_ID.fullmatch(case_id) for case_id in ids):
        raise ValueError("Mã hồ sơ không hợp lệ; chưa xóa hồ sơ nào.")
    if not ids:
        return {"deleted": [], "errors": {}}
    base = root.resolve(strict=True)
    targets = []
    for case_id in ids:
        folder = base / case_id
        if folder.is_symlink() or getattr(folder.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("Không xóa hồ sơ qua liên kết hoặc junction.")
        resolved = folder.resolve(strict=True)
        if resolved.parent != base or not resolved.is_dir():
            raise ValueError("Thư mục hồ sơ nằm ngoài phạm vi được phép.")
        for entry in resolved.iterdir():
            if entry.is_symlink() or getattr(entry.lstat(), "st_file_attributes", 0) & 0x400 or not entry.is_file():
                raise ValueError("Hồ sơ chứa liên kết hoặc thư mục bất thường; chưa xóa hồ sơ nào.")
        record = json.loads((resolved / "case.json").read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("case_id") != case_id:
            raise ValueError("Mã hồ sơ không khớp nội dung; chưa xóa hồ sơ nào.")
        targets.append((case_id, resolved))
    deleted, errors = [], {}
    for case_id, folder in targets:
        try:
            shutil.rmtree(folder)
        except OSError as error:
            errors[case_id] = str(error)
        else:
            deleted.append(case_id)
    return {"deleted": deleted, "errors": errors}


def update_review(case_id: str, status: str, note: str, root: Path = CASE_ROOT) -> dict:
    if not _CASE_ID.fullmatch(case_id) or status not in REVIEW_STATUSES:
        raise ValueError("Mã hồ sơ hoặc trạng thái không hợp lệ.")
    note = note.strip()
    if len(note) > 2000:
        raise ValueError("Ghi chú rà soát không được vượt 2.000 ký tự.")
    case_dir = root / case_id
    path = case_dir / "case.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["case_id"] != case_id:
        raise ValueError("Nội dung hồ sơ không khớp mã thư mục.")
    stamp = _now()
    record["review_history"].append({"at": stamp, "from": record["review_status"], "to": status, "note": note})
    record["review_status"] = status
    record["review_note"] = note
    record["review_updated_at"] = stamp
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    (case_dir / "report.html").write_text(_render_report(record, case_dir), encoding="utf-8")
    return record
