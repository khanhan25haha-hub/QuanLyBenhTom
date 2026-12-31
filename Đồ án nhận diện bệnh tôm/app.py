import base64
import hashlib
import io
import json
import threading
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from shrimp_ml import runtime as _runtime

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from shrimp_ml.casebook import CASE_ROOT, REVIEW_STATUSES, list_cases, save_case, update_review, update_observation
from shrimp_ml.case_table import render_case_table
from shrimp_ml.demo_features import POND_DIARY, append_pond_entry, assess_image_quality, read_image, save_report_csv
from shrimp_ml.inference import explain_loaded, load_checkpoint, predict_loaded
from shrimp_ml.dino_probe import PROBE_ID, PROBE_ROOT, probe_root, explain_probe, load_probe, predict_probe

from shrimp_ml.paths import MODEL_ROOT, REPORT_ROOT, ROOT, resolve_project_reference
from shrimp_ml.presentation import DATASETS, LABELS, MODEL_NAMES, VISUAL_CHECKS, label_name
from shrimp_ml.registry import get_datasets
from shrimp_ml.auto_selection import recommend_model
from shrimp_ml.action_guidance import render_action_guidance
from shrimp_ml.whiteleg_catalog import WHITELEG_DISEASES
from shrimp_ml.reference_evidence import render_source_evidence, render_source_audit
from shrimp_ml.disease_visuals import render_visual_guide
from shrimp_ml.disease_knowledge import TOPICS, matches_record, render_disease_details
from shrimp_ml.reference_catalog import render_tiger_catalog, render_github_sources
from shrimp_ml.release import get_release, EXTERNAL_DATASET
from shrimp_ml.pixel_panel import render_pixel_panel
from shrimp_ml.direct_upload import direct_image_upload

from shrimp_ml import visual_review11 as visual11
from shrimp_ml.prediction_catalog import render_prediction_catalog
from shrimp_ml.study_protocol import DEMO_DATASET_IDS, official_models

STUDY_MODEL_IDS = official_models()

TITLE = "Hệ thống hỗ trợ nhận diện bệnh trên tôm sú và tôm thẻ chân trắng"
DATASET_SPECIES = {
    "tiger_shrimp_bd": "Tôm sú",
    EXTERNAL_DATASET: "Tôm thẻ",
}
ANALYSIS_SOURCE_NAMES = {
    "tiger_shrimp_bd": "Tôm sú · TigerShrimpBD",
    EXTERNAL_DATASET: "Tôm thẻ · Roboflow v5",
    "shrimp_web_curated": "Dấu hiệu đốm trắng · Prawn and WSSV",
}
RELEASE = get_release(ROOT)
from shrimp_ml.study_protocol import get_protocol
STUDY = get_protocol()
if RELEASE.get("protocol") != "3x5":
    st.error("Không tải được cấu hình chính thức 3 × 5. Kiểm tra config/demo_release.json.")
    st.stop()
REFINED_ROOT = ROOT / "experiments" / RELEASE["run_id"]
REFINED_NAME = RELEASE["name"]
OFFICIAL = {(x["dataset_id"], x["model_id"]): x for x in STUDY["configurations"]}


def model_file(dataset, model, revision):
    return ROOT / OFFICIAL[dataset, model]["checkpoint"]


def cnn_model_root(dataset, model, revision):
    return model_file(dataset, model, revision).parents[2]


def model_report_path(dataset, model, revision):
    return ROOT / OFFICIAL[dataset, model]["report"]




def test_accuracy(dataset, model, revision):
    report = model_report_path(dataset, model, revision)
    if not report.is_file():
        return None
    details = json.loads(report.read_text(encoding="utf-8"))
    return details["test"]["accuracy"] if model == PROBE_ID else details["accuracy"]


def report_filename(prefix, signature):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{stamp}_{digest}.csv"


st.set_page_config(page_title=TITLE, page_icon="🦐", layout="wide")
theme_css = (ROOT / "assets" / "theme.css").read_text(encoding="utf-8")
st.markdown(f"<style>{theme_css}</style>", unsafe_allow_html=True)
st.markdown(f'''
<section class="hero">
  <div>
    <div class="hero-kicker">Đồ án công nghệ thông tin · Hỗ trợ quan sát sức khỏe tôm</div>
    <h1>{TITLE}</h1>
    <p>Tải ảnh tôm để xem loài, dấu hiệu nghi vấn và điểm dự đoán cho từng ảnh.</p>
    <div class="hero-tags"><span>🦐 Tôm sú</span><span>🦐 Tôm thẻ</span><span>📊 Kết quả có báo cáo test</span></div>
  </div>
  <div class="hero-side" aria-label="Quy trình sử dụng">
    <div class="hero-side-title">Quy trình trong 3 bước</div>
    <div class="flow-step"><span class="flow-number">01</span><div><strong>Chuẩn bị ảnh</strong><small>Chụp rõ toàn thân tôm</small></div></div>
    <div class="flow-step"><span class="flow-number">02</span><div><strong>Tải ảnh tôm</strong><small>Ảnh JPG hoặc PNG rõ nét</small></div></div>
    <div class="flow-step"><span class="flow-number">03</span><div><strong>Xem phân tích</strong><small>Dự đoán, biểu đồ và giải thích</small></div></div>
  </div>
</section>
<div class="intro-strip" aria-label="Thông tin hệ thống">
  <div class="intro-item"><span class="intro-icon">◫</span><div><strong>Hai nhóm tôm</strong><small>Tôm sú và Tôm thẻ</small></div></div>
  <div class="intro-item"><span class="intro-icon">✦</span><div><strong>3 bộ × 5 mô hình = 15 cấu hình</strong><small>Ba bộ sử dụng riêng · Bốn CNN và DINOv2</small></div></div>
  <div class="intro-item"><span class="intro-icon">↗</span><div><strong>Báo cáo minh bạch</strong><small>Xem accuracy và ma trận nhầm lẫn</small></div></div>
</div>
<div class="status-note"><span class="status-dot"></span><strong>Trạng thái tôm thẻ:</strong> Mô hình được huấn luyện theo nhãn nguồn và có báo cáo kiểm thử; chưa được xác nhận bằng xét nghiệm để chẩn đoán bệnh.</div>
''', unsafe_allow_html=True)


from concurrent.futures import ThreadPoolExecutor

@st.cache_resource(show_spinner=False)
def gpu_queue():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="warmup")

def load_ready(path, device):
    probe = Path(path).name == "linear_head.npz"
    target = torch.device(device)
    predictor = (load_probe if probe else load_checkpoint)(Path(path), target)
    if target.type == "cuda":
        (predict_probe if probe else predict_loaded)(Image.new("RGB", (224,224), (110,120,130)), predictor, target)
    return predictor

@st.cache_resource(max_entries=3, show_spinner=False)
def pending_predictor(path, modified, size, device):
    return gpu_queue().submit(load_ready, path, device)

def cached_predictor(path, modified, size, device):
    try:
        return pending_predictor(path, modified, size, device).result()
    except Exception:
        pending_predictor.clear(path, modified, size, device)
        raise

@st.cache_resource(show_spinner=False)
def ai_encoder():
    from shrimp_ml.ai_search import netfor
    return netfor("dinov2_linear_probe")

@st.cache_resource(max_entries=3,show_spinner=False)
def ai_bank(path, version):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)

@st.cache_resource
def inference_lock():
    return threading.Lock()


def species_route(values):
    tiger, white = values
    if tiger >= .72 and tiger - white >= .10:
        return "tiger_shrimp_bd"
    if white >= .60 and white > tiger and (tiger < .72 or white - tiger >= .03):
        return EXTERNAL_DATASET
    return None

def screening_path(code, routing=False):
    if code=="D1" and st.query_params.get("xem")=="dau-vang-10":
        return ROOT/"experiments/kiem_tra_anh_10/D1.npz"
    if code in ("D1","D2") and st.query_params.get("xem","") in ("","mot-ket-qua","kiem-tra-09","dau-vang-10","doi-chieu-d2","loai14"):
        if code=="D1":
            return ROOT/"experiments/kiem_tra_anh_04/D1.npz"
        return ROOT/"experiments/kiem_chung_6_benh_02/D2_clean.npz"
    if not routing and code in ("D1","D2") and st.query_params.get("xem")=="kiem-tra-07":
        return ROOT / "experiments/kiem_tra_anh_07" / (code+"_retry.npz")
    if code in ("D1","D2") and st.query_params.get("xem")=="kiem-tra-06":
        return ROOT / "experiments/kiem_tra_anh_06" / (code+".npz")
    if code in ("D1", "D2") and (routing or code == "D1" or st.query_params.get("xem") == "kiem-tra-04"):
        return ROOT / "experiments/kiem_tra_anh_04" / (code + ".npz")
    filename = {"D1":"D1_final.npz","D2":"D2_clean.npz"}[code]
    return ROOT / "experiments/kiem_chung_6_benh_02" / filename

def auto_species(query):
    path = ROOT/"experiments/kiem_tra_anh_09/species.npz"
    if st.query_params.get("xem","") in ("","loai14","doi-chieu-d2","mot-ket-qua"):
        path=ROOT/"experiments/loai14/species.npz"
    if st.query_params.get("xem")=="dau-vang-10":
        path=ROOT/"experiments/kiem_tra_anh_10/species.npz"
    router = ai_bank(path,path.stat().st_mtime_ns)
    margin = float((query @ router["w"])[0]+router["bias"])
    return (EXTERNAL_DATASET if margin>0 else "tiger_shrimp_bd"), margin

def ai_scan(im):
    from shrimp_ml.ai_search import encode, prep, ROOT as store, IDS
    with inference_lock():
        query = encode(ai_encoder(), [prep(im)])
    if st.query_params.get("xem","") in ("","mot-ket-qua","kiem-tra-09","dau-vang-10","doi-chieu-d2","loai14"):
        key, margin = auto_species(query)
        return query, key if abs(margin)>=0.8473 else None
    similarity = {}
    for key in ("tiger_shrimp_bd", EXTERNAL_DATASET):
        path = screening_path(IDS[key], routing=True)
        bank = ai_bank(path, path.stat().st_mtime_ns)
        similarity[key] = float(sum(sorted((query @ bank["x"].T)[0])[-5:])/5)
    selected = species_route((similarity["tiger_shrimp_bd"], similarity[EXTERNAL_DATASET]))
    if selected is None:
        # Independent species fallback, never a replacement for either disease classifier.
        route_path = ROOT / "experiments/kiem_tra_anh_05/species.npz"
        if st.query_params.get("xem")=="kiem-tra-06":
            route_path=ROOT / "experiments/kiem_tra_anh_06/species.npz"
        if route_path.is_file():
            import math
            router = ai_bank(route_path, route_path.stat().st_mtime_ns)
            logit = float((query @ router["w"])[0] + router["bias"])
            t = float(router["threshold"])
            if abs(logit) >= math.log(t / (1 - t)):
                candidate = EXTERNAL_DATASET if logit > 0 else "tiger_shrimp_bd"
                # Keep the species unresolved if the fallback contradicts the closest group.
                if similarity[candidate] < max(similarity.values()):
                    return query, None
                path = screening_path(IDS[candidate], routing=True)
                bank = ai_bank(path, path.stat().st_mtime_ns)
                if float((query @ bank["x"].T).max()) >= float(bank["support_threshold"]):
                    selected = candidate
    return query, selected

def ai_answer(query, key):
    from shrimp_ml.ai_search import classifier_scores, ROOT as store, IDS
    path = screening_path(IDS[key])
    bank = ai_bank(path, path.stat().st_mtime_ns)
    scores = classifier_scores(bank, query)
    order = sorted([(str(label),float(score)) for label,score in zip(bank["labels"],scores[0])],key=lambda item:-item[1])
    # Lower 5th percentile of maximum cosine similarity on each validation split.
    threshold = float(bank["support_threshold"])
    weak = float((query @ bank["x"].T).max()) < threshold
    return dict(prediction=order[0][0], confidence=order[0][1], probabilities=order, overlay=None, low_support=weak), path

def related_conditions(key, widget):
    from shrimp_ml.whiteleg_catalog import WHITELEG_DISEASES
    from shrimp_ml.reference_catalog import TIGER_DISEASES
    from shrimp_ml.disease_knowledge import TOPIC_CODES
    records = WHITELEG_DISEASES if key == EXTERNAL_DATASET else TIGER_DISEASES
    from shrimp_ml.prediction_catalog import trained_rows, trained_filter
    available=trained_rows(records,key)
    with st.expander(f"Tra cứu · {len(available)} bệnh và dấu hiệu đã học"):
        code=trained_filter(st,"Chọn bệnh hoặc dấu hiệu",available,widget+"_"+key)
        for r in available:
            if code and code!=r["code"]:
                continue
            st.markdown("**"+r["name"]+" · "+r["code"]+"**")
            st.write(r["watch"])
            if r.get("url"):
                st.markdown(f"[{r['source']}]({r['url']})")

D2_12 = ROOT / "experiments/D2_dot12/efficientnet_b013.pt"

@st.cache_resource(show_spinner=False)
def load_d2_12(version, device):
    from torchvision.models import efficientnet_b0
    m = efficientnet_b0(weights=None,num_classes=4)
    m.load_state_dict(torch.load(D2_12,map_location="cpu",weights_only=True))
    return m.eval().to(device)

@torch.inference_mode()
def classify_d2_12(im):
    from PIL import ImageOps
    from torchvision.transforms import ToTensor, Normalize
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = ImageOps.exif_transpose(im).convert("RGB").resize((256,256)).resize((224,224))
    x = Normalize([.485,.456,.406],[.229,.224,.225])(ToTensor()(img))[None].to(device)
    with inference_lock():
        m = load_d2_12(D2_12.stat().st_mtime_ns,device)
        probs = m(torch.cat([x,x.flip(3),x.flip(2),x.flip((2,3))])).softmax(1).mean(0).tolist()
    ranked = sorted(zip(("D4_Healthy","D4_IMNV","D4_TSV","D4_WSSV"),probs),key=lambda a:-a[1])
    return dict(prediction=ranked[0][0],confidence=ranked[0][1],probabilities=ranked,overlay=None,
                test_accuracy=25/30,low_support=False),D2_12

def main_answer(query,key,im):
    if key == EXTERNAL_DATASET:
        return classify_d2_12(im)
    return ai_answer(query,key)

def ai_display(items, token, save, *, manual_dataset=False):
    import uuid
    species = {"tiger_shrimp_bd":"Tôm sú", EXTERNAL_DATASET:"Tôm thẻ chân trắng"}
    summary = []
    seen = {}
    for n,(name,content,query,suggested) in enumerate(items,1):
        if len(items) > 1:
            st.text(f"Hình {n} · {name}")
        digest = hashlib.sha256(content).hexdigest()
        if digest in seen:
            st.warning(f"Hình {n} trùng nội dung với hình {seen[digest]}.")
            continue
        seen[digest] = n
        if query is None:
            st.warning(f"Hình {n} không đọc hoặc phân tích được. Hãy kiểm tra định dạng và thử lại.")
            continue
        key = suggested
        if key is None:
            key = auto_species(query)[0]
        result, path = main_answer(query,key,read_image(content))
        score = result["confidence"]
        tag = result["prediction"]
        title = label_name(tag)
        uncertain = suggested is None or result["low_support"] or score < .50 or bool(prediction_review(result))
        display = species[key] + (" (ước đoán)" if suggested is None else "")
        with st.container(border=True):
            st.subheader(display + " · " + title, anchor=False)
            if path == D2_12:
                st.caption("D2 · EfficientNet-B0 · 25/30 ảnh kiểm tra nội bộ đúng (83,33 %) khi biết loài.")
            if uncertain:
                st.caption("Dự đoán chưa chắc chắn. Hãy đối chiếu bằng ảnh rõ toàn thân, đủ sáng.")
            if not result["low_support"]:
                st.caption(f"Điểm phân loại bệnh theo loài dự đoán · {score:.2%}")
            else:
                st.caption("Ảnh khác nhiều so với tập học. Chỉ hiển thị nhãn gần nhất.")
        if manual_dataset and len(items) == 1 and not result["low_support"]:
            with st.expander("Đối chiếu điểm các nhãn đã học"):
                render_prediction_catalog(key, result["probabilities"])
        if uncertain:
            title = "Chưa chắc chắn · " + title
        summary.append([n,name,display,title,None if result["low_support"] else round(score*100,2)])
        im = read_image(content)
        if suggested is None or result["low_support"]:
            continue
        with st.expander("Đối chiếu vùng màu trên ảnh"):
            visual11.review(key,im)
        if len(items)==1:
            marker = f"ai_record_{token}_{key}"
            manual = st.button("Lưu hồ sơ",key=marker+"_button") if not save else False
            if marker not in st.session_state and (manual or save):
                uid=uuid.uuid4().hex
                try:
                    record=save_case(image=im,overlay=None,image_name=name,image_sha256=hashlib.sha256(content).hexdigest(),
                        result=result,dataset_id=key,dataset_name=DATASETS[key]["title"],dataset_source_url=registry[key].get("source_url",""),
                        model_id="efficientnet_b0" if path==D2_12 else "ai_two_stage",model_name="EfficientNet-B0 · D2 đợt 12" if path==D2_12 else "DINOv2 · Phân loại hai bước",revision=path.parent.name,checkpoint_path=path,
                        image_quality=assess_image_quality(im),pond_code="Chưa nhập",sample_code="TC-"+uid[:12],
                        species_recorded="Chưa xác định",lookup_id=uid,
                        observation_note="Loài dự đoán · "+species[key]+" · "+title,
                        save_mode="manual" if manual else "automatic")
                    st.session_state[marker]=record["case_id"]
                except (OSError,ValueError,KeyError) as exc:
                    st.warning(f"Chưa lưu được hồ sơ · {exc}")
            if marker in st.session_state:
                st.caption("Đã lưu hồ sơ · "+st.session_state[marker][:8])
    if len(items)>1 and summary:
        st.download_button("Tải kết quả",pd.DataFrame(summary,columns=["Hình","Tên ảnh","Loài","Kết quả","Điểm nhãn đầu (%)"]).to_csv(index=False).encode("utf-8-sig"),"ket_qua.csv")

def clear_analysis_uploads():
    st.session_state["analysis_upload_generation"] += 1
    for key in ("ai_scans", "shrimp_result", "batch_result", "lookup_cases", "lookup_save_errors",
                "pixel_background", "pixel_analysis"):
        st.session_state.pop(key, None)


@st.dialog("Ảnh và kết quả phân tích", width="large")
def show_batch_image(row, content):
    if st.button("← Quay lại danh sách", key="close_batch_image", type="primary"):
        st.rerun()
    st.markdown(f"### Hình {row['Hình số']}")
    st.image(read_image(content), caption=row["Tên ảnh"], width="stretch")
    st.write("**Dự đoán:** " + row["Dự đoán"])
    st.write(f"**Điểm mô hình:** {row['Điểm nhãn (%)']:.2f}%")
    st.write("**Dấu hiệu cần đối chiếu:** " + row["Dấu hiệu cần đối chiếu"])
    st.caption("Dự đoán từ ảnh chưa xác nhận tác nhân gây bệnh. Đối chiếu trên ảnh gốc và kiểm tra thực tế.")


def analyze_image(image, predictor, device, dataset, model, revision):
    result = (explain_probe(image, predictor, device) if model == PROBE_ID
              else explain_loaded(image, predictor, device))
    accuracy = test_accuracy(dataset, model, revision)
    if accuracy is not None:
        result["test_accuracy"] = accuracy
    return result


def predict_batch(inputs, dataset, model, path, revision):
    rows, issues, seen = [], [], set()
    details = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        stat = path.stat()
        with inference_lock():
            predictor = cached_predictor(str(path), stat.st_mtime_ns, stat.st_size, str(device))
            with st.spinner("Đang xử lý ảnh theo thứ tự..."):
                for image_number, (name, content) in enumerate(inputs, start=1):
                    digest = hashlib.sha256(content).hexdigest()
                    if digest in seen:
                        issues.append(f"Hình {image_number} · {name}: ảnh trùng nội dung, đã bỏ qua.")
                        continue
                    seen.add(digest)
                    if len(content) > 12 * 1024 * 1024:
                        issues.append(f"Hình {image_number} · {name}: vượt giới hạn 12 MB.")
                        continue
                    try:
                        batch_image = read_image(content)
                        quality = assess_image_quality(batch_image)
                        prediction = analyze_image(batch_image, predictor, device, dataset, model, revision)
                        if prediction["overlay"] is not None:
                            prediction["overlay"].thumbnail((1600, 1600))
                        ranking = prediction["probabilities"]
                        rows.append({
                            "Hình số": image_number,
                            "Tên ảnh": name,
                            "Dự đoán": label_name(prediction["prediction"]),
                            "Dấu hiệu cần đối chiếu": VISUAL_CHECKS.get(prediction["prediction"], "Đối chiếu dấu hiệu trên ảnh gốc và kiểm tra thực tế."),
                            "Điểm nhãn (%)": round(prediction["confidence"] * 100, 2),
                            "Chênh 2 nhãn (điểm %)": round((ranking[0][1] - ranking[1][1]) * 100, 1),
                            "Chất lượng ảnh": quality["status"],
                            "Lưu ý ảnh": " ".join(quality["warnings"]),
                        })
                        details[image_number] = prediction
                    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                        issues.append(f"Hình {image_number} · {name}: không đọc được ảnh. Hãy mở tệp và xuất lại thành JPG hoặc PNG.")
            del predictor
    except Exception as error:
        issues.append(f"Không chạy được mô hình cho {ANALYSIS_SOURCE_NAMES[dataset]}: {error}")
    return rows, issues, details


NEGATIVE_IMAGE_LABELS = {"Healthy", "D4_Healthy", "No_White_Spot_Annotated"}
CLOSE_SCORE_GAP = 0.10


def prediction_review(result):
    if result["prediction"] in NEGATIVE_IMAGE_LABELS:
        return "Cần xem lại · nhãn chưa cho thấy dấu hiệu"
    ranking = result["probabilities"]
    if len(ranking) > 1 and ranking[0][1] - ranking[1][1] < CLOSE_SCORE_GAP:
        return "Cần xem lại · hai điểm gần nhau"
    return None


def render_batch_results(inputs, dataset, rows, details, signature):
    if rows:
        reviewed_rows = []
        for row in rows:
            reason = prediction_review(details[row["Hình số"]])
            if not reason and row["Lưu ý ảnh"]:
                reason = "Cần xem lại · chất lượng ảnh"
            reviewed_rows.append({**row, "Rà soát": reason or "Đối chiếu dấu hiệu"})
        review_queue = [row for row in reviewed_rows if row["Rà soát"].startswith("Cần xem lại")]
        count_col, review_col = st.columns(2)
        count_col.metric("Ảnh đã phân tích", len(reviewed_rows))
        review_col.metric("Ảnh cần xem lại", len(review_queue))
        only_review = st.checkbox("Chỉ xem ảnh cần xem lại", key=f"batch_review_only_{dataset}")
        if st.button("Lưu báo cáo nhiều ảnh vào ổ D", key=f"export_batch_{dataset}"):
            path = save_report_csv(reviewed_rows, report_filename("phan_tich_nhieu_anh", (dataset, signature)))
            st.success(f"Đã lưu: {path}")
        rows = review_queue if only_review else reviewed_rows
        if not rows:
            st.info("Không có ảnh nào được đánh dấu cần xem lại trong lượt này.")
            return
        thumbnail_rows = []
        for row in rows:
            thumbnail = read_image(inputs[row["Hình số"] - 1][1]).copy()
            thumbnail.thumbnail((240, 180))
            buffer = io.BytesIO()
            thumbnail.save(buffer, format="PNG")
            thumbnail_rows.append({
                "Hình số": row["Hình số"],
                "Ảnh dấu hiệu": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
                "Rà soát": row["Rà soát"],
                **{key: value for key, value in row.items() if key not in {"Hình số", "Rà soát"}},
            })
        st.dataframe(
            pd.DataFrame(thumbnail_rows), hide_index=True, width="stretch", row_height=140,
            key=f"batch_results_table_{dataset}",
            column_config={
                "Ảnh dấu hiệu": st.column_config.ImageColumn("Ảnh dấu hiệu", width="medium", help="Ảnh gốc đã tải lên, tương ứng với số hình và dự đoán trong cùng hàng."),
                "Hình số": st.column_config.NumberColumn(width="small"),
                "Dự đoán": st.column_config.TextColumn(width="medium"),
                "Rà soát": st.column_config.TextColumn(width="medium"),
                "Dấu hiệu cần đối chiếu": st.column_config.TextColumn(width="large"),
            },
        )
        st.subheader("Biểu đồ dự đoán từng ảnh")
        for row in rows:
            number = row["Hình số"]
            with st.container(border=True):
                st.markdown(f"**Hình {number}** · {row['Tên ảnh']}")
                st.write(f"**Dự đoán:** {row['Dự đoán']} · **Điểm mô hình:** {row['Điểm nhãn (%)']:.2f}%")
                render_prediction_chart(prediction_scores(details[number]["probabilities"]))
        viewer_columns = st.columns([4, 1])
        with viewer_columns[0]:
            chosen_image = st.selectbox(
                "Hình cần xem chi tiết", range(len(rows)),
                format_func=lambda index: f"Hình {rows[index]['Hình số']} · {rows[index]['Tên ảnh']}",
                key=f"batch_detail_choice_{dataset}_{only_review}_" + hashlib.sha256(repr(signature).encode()).hexdigest()[:12],
            )
        with viewer_columns[1]:
            st.write("")
            if st.button("Phóng to ảnh", key=f"open_batch_image_{dataset}", width="stretch"):
                row = rows[chosen_image]
                show_batch_image(row, inputs[row["Hình số"] - 1][1])
        row = rows[chosen_image]
        number = row["Hình số"]
        with st.container(border=True):
            st.subheader(f"Hình {number} · {row['Tên ảnh']}")
            render_result(dataset, details[number], read_image(inputs[number - 1][1]), show_chart=False)


def prediction_scores(probabilities):
    return pd.DataFrame(
        [(label_name(label), value * 100) for label, value in probabilities],
        columns=["Bệnh / trạng thái dự đoán", "Điểm mô hình (%)"],
    ).set_index("Bệnh / trạng thái dự đoán")


def comparison_score_table(rankings, winners):
    scores = pd.DataFrame(rankings).mul(100)
    averages = scores.mean(axis=1).where(scores.notna().all(axis=1))
    summary = scores.assign(**{
        "Điểm trung bình (%)": averages,
        "Số mô hình xếp đầu": [winners[label] for label in scores.index],
    }).sort_values("Điểm trung bình (%)", ascending=False, kind="stable")
    return summary.rename(index=label_name).rename_axis("Bệnh / trạng thái").reset_index()


def render_prediction_chart(scores):
    st.vega_lite_chart(scores.reset_index(), {
        "mark": {"type": "bar", "color": "#47dfbd"},
        "encoding": {
            "y": {"field": "Bệnh / trạng thái dự đoán", "type": "nominal", "sort": "-x",
                  "axis": {"title": None, "labelLimit": 420}},
            "x": {"field": "Điểm mô hình (%)", "type": "quantitative", "scale": {"domain": [0, 100]}},
            "tooltip": [{"field": "Bệnh / trạng thái dự đoán", "type": "nominal"},
                        {"field": "Điểm mô hình (%)", "type": "quantitative", "format": ".2f"}],
        },
        "height": max(200, len(scores) * 48),
    }, width="stretch")


def render_result(dataset_id, result, original_image, *, show_chart=True):
    if dataset_id == "shrimp_web_curated":
        st.warning("D3 chỉ mô tả dấu hiệu được chú thích; chưa xác nhận WSSV hoặc loài bằng xét nghiệm.")
    if dataset_id == EXTERNAL_DATASET:
        st.warning("Kết quả Tôm thẻ theo nhãn cộng đồng; cần kiểm tra chuyên môn để xác nhận bệnh.")
    info = DATASETS[dataset_id]
    name, detail = LABELS.get(result["prediction"], (result["prediction"], "Chưa có mô tả cho lớp này."))
    prediction = result["prediction"]
    review = prediction_review(result)
    with st.container(border=True):
        st.caption("KẾT QUẢ SÀNG LỌC  /  " + ANALYSIS_SOURCE_NAMES[dataset_id])
        st.subheader("Chưa đủ căn cứ xác định bệnh" if review else name)
        if review:
            st.info(review)
        st.write(f"**Nhãn đứng đầu của mô hình chính** · {name}  ·  **{result['confidence']:.2%}**")
        st.caption("Điểm xếp hạng giữa các nhãn đã học. Ảnh đơn lẻ chưa xác nhận hoặc loại trừ bệnh.")
        if show_chart:
            render_prediction_chart(prediction_scores(result["probabilities"]))
    visual11.review(dataset_id, original_image)
    if not review:
        st.info("Quan sát trên ảnh gốc · " + VISUAL_CHECKS.get(prediction, detail))
    if result["overlay"] is not None:
        heat_method = result.get("heatmap_method", "grad_cam")
        st.markdown("#### Cách đọc vùng màu")
        original_col, heat_col = st.columns(2, gap="large")
        with original_col:
            st.image(original_image, caption="Ảnh gốc · dùng để xem dấu hiệu thực tế", width="stretch")
        with heat_col:
            st.image(result["overlay"], caption="Vùng nhạy với mô hình" if heat_method == "gradient_input" else "Grad-CAM cho nhãn được dự đoán", width="stretch")
        st.markdown('<div class="heat-scale"></div>', unsafe_allow_html=True)
        st.markdown('<div class="heat-legend"><span>Xanh đậm / xanh lam<br><b>Ảnh hưởng thấp</b></span><span>Xanh lục / vàng<br><b>Ảnh hưởng trung bình</b></span><span>Cam / đỏ<br><b>Ảnh hưởng cao</b></span></div>', unsafe_allow_html=True)
        focus = result.get("heatmap_focus")
        if focus:
            st.write(f"Trong lưới 3 × 3 của ảnh, vùng có tín hiệu nổi bật nhất nằm ở **{focus}**. Hãy so với ảnh gốc để xem vùng đó là tôm, nền hay chữ trên ảnh.")
        else:
            st.write("Bản đồ màu không tập trung rõ vào một vùng của ảnh; không thể chỉ ra một khu vực nổi bật đáng tin cậy.")
        st.caption("Màu được phủ bán trong suốt lên ảnh gốc. Đỏ chỉ vùng ảnh tác động tương đối mạnh đến điểm của nhãn đã chọn, không có nghĩa đó là chỗ bị bệnh hoặc dự đoán đã đúng. Vùng nổi bật có thể là nền, bóng hoặc chữ.")
        if heat_method == "gradient_input":
            st.caption("DINOv2 dùng độ nhạy gradient của ảnh đầu vào; vùng sáng chỉ cho thấy điểm mô hình nhạy với thay đổi tại đó, không phải vị trí bệnh được gán nhãn.")
    else:
        st.warning("Không tạo được vùng nổi bật có ý nghĩa cho ảnh này.")


registry = get_datasets()
available_ids = [key for key in DEMO_DATASET_IDS if key in registry]
if not available_ids:
    st.error("Không tìm thấy cấu hình bộ dữ liệu.")
    st.stop()

if st.query_params.get("xem")=="loai14":
    folder=ROOT/"experiments/loai14"
    records=json.loads((folder/"split.json").read_text("utf8"))
    st.title("Nhận diện loài · Ảnh cận cảnh")
    st.caption("Bốn ảnh GBIF có nhãn loài. Mỗi ảnh được cắt cùng một vùng giữa khung. Không có nhãn bệnh để đối chiếu.")
    old_path=ROOT/"experiments/kiem_tra_anh_09/species.npz"
    baseline=ai_bank(old_path,old_path.stat().st_mtime_ns)
    choices={"D1":"Tôm sú","D2":"Tôm thẻ chân trắng"}
    cols=st.columns(2)
    for i,record in enumerate(records[:4]):
        assert record["split"]=="newtest"
        with Image.open(ROOT/record["path"]) as src:
            from PIL import ImageOps
            pic=ImageOps.exif_transpose(src).convert("RGB")
        w,h=pic.size
        crop=pic.crop((int(.24*w),int(.17*h),int((.24+.52)*w),int(.83*h)))
        q,_=ai_scan(crop)
        key,margin=auto_species(q)
        code="D2" if key==EXTERNAL_DATASET else "D1"
        prev="D2" if float((q@baseline["w"])[0]+baseline["bias"])>0 else "D1"
        with cols[i%2].container(border=True):
            st.image(crop,width=310)
            st.markdown(f"**Ảnh {i+1} · {choices[code]}**")
            st.write("Bản cũ · "+choices[prev]+"  /  Nguồn · "+choices[record["code"]])
            st.caption(record["author"]+" · "+record["license"])
            st.markdown("[Đối chiếu GBIF]("+record["source"]+") · [Ảnh gốc]("+record["url"]+")")
    st.info("Tập GBIF cũ sau lọc · bản cũ đúng 11/14, bản mới đúng 10/14. Trên 524 ảnh tôm sú và 30 ảnh tôm thẻ nội bộ, cả hai bản đúng lần lượt 524 và 26 ảnh.")
    st.link_button("Kiểm tra lại ảnh đốm trắng","http://127.0.0.1:8501/?xem=doi-chieu-d2")
    st.stop()

if st.query_params.get("xem") == "doi-chieu-d2":
    st.title("Tôm thẻ · Đối chiếu ảnh ngoài tập học")
    st.caption("Tự nhận loài trước khi phân loại bệnh. Kết quả có thể sai khi ảnh chỉ có một phần cơ thể.")
    folder=ROOT/"experiments/D2_web13"
    for i,(file,source,ref,expected) in enumerate([
        ("1-38.png","1.txt","#page=13","Hoại tử cơ (IMNV) · Embrapa, Hình 3"),
        ("2-36.png","2.txt","#page=9","Đốm trắng (WSSV) · UNIFACEX, Hình 1")],1):
        raw=(folder/file).read_bytes()
        pic=read_image(raw)
        query,guess=ai_scan(pic)
        with st.container(border=True):
            st.image(pic,width=360)
            ai_display([(file,raw,query,guess)],"review13_"+str(i),False)
            st.markdown("Nguồn ghi **Tôm thẻ · "+expected+"** · [Đọc tài liệu]("+(folder/source).read_text().strip()+ref+")")
            if i==2:
                st.caption("Ảnh gần trùng một mẫu từng đối chiếu, không tính là phép thử độc lập mới.")
            if (guess or auto_species(query)[0]) != EXTERNAL_DATASET:
                r,_=classify_d2_12(pic)
                st.caption("Khi chỉ định đúng loài tôm thẻ · "+label_name(r["prediction"])+f" · {r['confidence']:.2%}")
    st.link_button("Về trang phân tích","http://127.0.0.1:8501/")
    st.stop()

if st.query_params.get("xem")=="dau-vang-10":
    st.title("Tôm sú · Đối chiếu ảnh đầu vàng")
    st.caption("Ảnh đã dùng để học. Nhóm bên trái có dấu hiệu đầu vàng, nhóm bên phải là đối chứng theo nguồn.")
    sample=(ROOT/"experiments/kiem_tra_anh_10/input.jpg").read_bytes()
    st.image(sample,width=400)
    ai_display([("input.jpg",sample,*ai_scan(read_image(sample)))],"yellow10",False)
    st.info("Bản thử riêng. Độ chính xác D1 trên 524 ảnh giảm từ 434 xuống 432 ảnh đúng.")
    st.stop()

if st.query_params.get("xem") in ("mot-ket-qua","kiem-tra-09"):
    st.title("Kiểm tra ảnh có nguồn")
    folder = ROOT / "experiments/kiem_tra_anh_03"
    entries = json.loads((folder/"cases.json").read_text("utf8"))
    if st.query_params.get("xem")=="kiem-tra-09":
        extra=ROOT/"experiments/kiem_tra_anh_09"
        for i,sp in [(0,"D1"),(4,"D2")]:
            entries.append(dict(file=str(extra/f"{i}.jpg"),species=sp,credit="Wikimedia Commons",source=(extra/f"{i}.txt").read_text()))
    batch = []
    for entry in entries:
        content = (folder/entry["file"]).read_bytes()
        query, guess = ai_scan(read_image(content))
        batch.append((Path(entry["file"]).name,content,query,guess))
    ai_display(batch,"sample08",False)
    st.subheader("Nhãn nguồn để đối chiếu")
    for n,entry in enumerate(entries,1):
        a,b=st.columns([1,3])
        a.image(str(folder/entry["file"]))
        label = "Tôm sú · Đốm trắng" if entry["species"]=="D1" else "Tôm thẻ · Hoại tử cơ"
        if n>3:
            label=("Tôm sú" if entry["species"]=="D1" else "Tôm thẻ") + " · Chưa có nhãn bệnh"
        b.markdown(f"Hình {n} · {label} · [{entry['credit']}]({entry['source']})")
    st.link_button("Tải ảnh của bạn","http://127.0.0.1:8501/")
    st.stop()

def replay_naca():
    import pandas as pd
    fresh = st.query_params.get("xem")=="kiem-tra-moi"
    folder = ROOT / ("experiments/kiem_chung_6_benh_02" if fresh else "reports/kiem_tra_loai_01")
    seventh = st.query_params.get("xem")=="kiem-tra-07"
    sixth = st.query_params.get("xem")=="kiem-tra-06"
    fifth = st.query_params.get("xem")=="kiem-tra-05"
    fourth = st.query_params.get("xem")=="kiem-tra-04"
    third = st.query_params.get("xem") in ("kiem-tra-03","kiem-tra-04","kiem-tra-05","kiem-tra-06","kiem-tra-07")
    st.title("Đợt 7 · Kiểm tra sau huấn luyện" if seventh else "Đợt 6 · Kiểm tra khả năng nhận diện" if sixth else "Đợt 5 · Đối chiếu ảnh trong giáo trình" if fifth else "Đợt 4 · Kiểm tra D1 và D2 huấn luyện lại" if fourth else "Kiểm tra ảnh ngoài · Đợt 3" if third else ("Kiểm tra ảnh ngoài · Đợt 2" if fresh else "Kiểm tra ảnh ngoài · NACA"))
    st.caption("Không lưu vào hồ sơ ao. Cột tự động chỉ dùng ảnh. Cột kiểm tra bệnh dùng loài theo nguồn để tách riêng hai loại lỗi.")
    labels = {"D1":"Tôm sú","D2":"Tôm thẻ"}
    keys = {"D1":"tiger_shrimp_bd","D2":EXTERNAL_DATASET}
    names = {"WSSV":"Đốm trắng","Yellow Head":"Đầu vàng","D4_TSV":"Taura","D4_IMNV":"Hoại tử cơ","D4_WSSV":"Đốm trắng"}
    if seventh:
        folder=ROOT/"experiments/kiem_tra_anh_07"
        names["VIB"]="Bệnh đuôi trắng do vi khuẩn"
        records=[dict(file=f"q{n}.jpg",species="D1",label="WSSV",credit="Bùi Quang Tề · Hình 65",source=(ROOT/"experiments/kiem_tra_anh_05/bqt.url.txt").read_text().strip()+"#page=34") for n in (170,171)]
        records.append(dict(file="vib.png",species="D2",label="VIB",credit="Hình 1A · ngoài phạm vi",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC3288001/"))
        st.caption("Hai ảnh tôm sú cùng giáo trình với ảnh học. Ảnh tôm thẻ chỉ chấm loài vì bệnh nằm ngoài các lớp đã học.")
    elif sixth:
        folder=ROOT / "experiments/kiem_tra_anh_06"
        records=json.loads((folder/"cases.json").read_text("utf8"))
        names["IHHNV"]="IHHNV"
        st.caption("Bản thử riêng. Nhãn theo chú thích Thần Vương. Ảnh IHHNV chỉ chấm loài vì D2 chưa học bệnh này. Điểm hiển thị là điểm nhãn đã học, không phải điểm IHHNV.")
    elif fifth:
        folder = ROOT / "experiments/kiem_tra_anh_05"
        records = json.loads((folder/"cases.json").read_text("utf8"))
        st.caption("Bệnh học thủy sản, phần 2 · Nhãn theo hình và mục trong sách, chưa có xét nghiệm từng con. Ba ảnh được giữ ngoài tập huấn luyện.")
    elif fourth:
        folder = ROOT / "experiments/kiem_tra_anh_04"
        records = json.loads((folder/"cases.json").read_text("utf8"))
        st.caption("Hai ảnh mới cùng trang nguồn với một ảnh huấn luyện. Nhãn theo chú thích ảnh. D2 ở đây là bản thử nghiệm, trang chính vẫn dùng bộ phân loại bệnh D2 trước đó.")
        st.link_button("Kiểm tra lại ba ảnh cũ bằng bản đang dùng", "http://127.0.0.1:8501/?xem=kiem-tra-03")
    elif third:
        folder = ROOT / "experiments/kiem_tra_anh_03"
        records = json.loads((folder/"cases.json").read_text("utf8"))
        st.caption("Ba ảnh đối chiếu theo chú thích nguồn. Đã loại một ảnh trùng D2 và một ảnh chỉ có vỏ. Mẫu nhỏ, chưa thể suy rộng.")
    elif fresh:
        all_rows=json.loads((folder/"checked.json").read_text("utf8"))
        records=[r for r in all_rows if r["role"]=="test"]
        st.caption("Chỉ tính hai ảnh trong Hình 6 của cùng bài báo. Đã loại chín ảnh nghi trùng hoặc từng dùng. Kết quả nhỏ này chưa đại diện cho ảnh chụp tại ao.")
    else:
        records = json.loads((folder/"before.json").read_text("utf8"))
        st.caption("Bản mới đã loại nhóm ảnh cùng nguồn với Hình 5 trong tập học. Sáu ảnh này đã được xem trong quá trình phát triển.")
    output = []
    for record in records:
        with Image.open(folder/record["file"]) as pic:
            query, auto = ai_scan(pic)
        actual = record["species"]
        auto_name = "Chưa rõ loài"
        if auto:
            ar,_ = ai_answer(query,auto)
            auto_name = "Chưa đủ căn cứ" if ar["low_support"] or ar["confidence"]<.5 or prediction_review(ar) else names.get(ar["prediction"],label_name(ar["prediction"]))
        result,_ = ai_answer(query,keys[actual])
        label = result["prediction"]
        output.append({"Ảnh":record["file"],"Loài nguồn":labels[actual],"Loài tự động":labels.get(next((d for d,v in keys.items() if v==auto),None),"Chưa rõ"),
                       "Sàng lọc tự động":auto_name,"Bệnh nguồn":names[record["label"]],"Nhãn đầu khi biết loài":names.get(label,label_name(label)),
                       "Điểm":f"{result['confidence']:.2%}","Khớp nhãn":label==record["label"],
                       "Tự động đúng cả hai":auto==keys[actual] and label==record["label"] and not result["low_support"] and result["confidence"]>=.5 and not prediction_review(result),
                       "Cảnh báo": "Khác tập học" if result["low_support"] else ("Điểm chưa rõ" if prediction_review(result) or result["confidence"]<.5 else "—")})
    a,b,c=st.columns(3)
    a.metric("Đúng loài tự động",str(sum(r["Loài nguồn"]==r["Loài tự động"] for r in output))+f"/{len(output)}")
    supported = [r for r in output if r["Bệnh nguồn"] not in ("IHHNV","Bệnh đuôi trắng do vi khuẩn")]
    b.metric("Nhãn đầu đúng khi biết loài",str(sum(r["Khớp nhãn"] for r in supported))+f"/{len(supported)}")
    c.metric("Tự động đúng cả hai, đủ điểm",str(sum(r["Tự động đúng cả hai"] for r in supported))+f"/{len(supported)}")
    st.caption("Điểm trong bảng là điểm nhãn đầu khi cung cấp loài đúng. Cột tự động chỉ sử dụng ảnh. Trường hợp khác tập học hoặc điểm yếu được tính là chưa đạt.")
    st.dataframe(pd.DataFrame(output),hide_index=True,width="stretch")
    if fifth:
        with st.expander("Đối chiếu kết quả nội bộ trước và sau huấn luyện"):
            summary = json.loads((folder/"routing.json").read_text("utf8"))
            st.caption("Đúng loài trên bộ kiểm tra gốc. Ảnh chưa nhận diện được vẫn tính vào mẫu số.")
            for idx, name in enumerate(("D1 · Tôm sú", "D2 · Tôm thẻ")):
                a0, _, total = summary["old_test"][idx]
                a1 = summary["test"][idx][0]
                st.write(f"{name} · {a0}/{total} → {a1}/{total}")
            st.caption("Trang chính dùng bộ chọn loài mới. Bộ phân loại bệnh D1 và D2 vẫn giữ bản trước vì các bản thử chưa cải thiện đồng thời độ chính xác và lỗi cần giảm.")
            st.dataframe(pd.read_csv(folder/"comparison.csv"), hide_index=True, width="stretch")
        st.download_button("Tải kết quả kiểm tra ảnh ngoài",pd.DataFrame(output).to_csv(index=False).encode("utf-8-sig"),"kiem_tra_anh_05.csv")
    for idx,(record,r) in enumerate(zip(records,output)):
        with st.container(border=True):
            left,right=st.columns([1,3])
            left.image(str(folder/record["file"]))
            right.markdown(f"**Hình {idx+1} · {r['Loài nguồn']} · {r['Bệnh nguồn']}**")
            right.write(f"Loài tự động · {r['Loài tự động']} · {r['Sàng lọc tự động']}  |  Khi chọn đúng loài · {r['Nhãn đầu khi biết loài']} ({r['Điểm']})")
            if record["label"] in ("IHHNV","VIB"):
                right.info("Ngoài lớp bệnh đã học · không tính vào điểm nhận diện bệnh")
            elif r["Tự động đúng cả hai"]:
                right.success("Khớp cả loài và bệnh theo nguồn")
            elif r["Loài tự động"] == "Chưa rõ":
                right.info("Chưa nhận diện được loài")
            elif r["Loài tự động"] != r["Loài nguồn"]:
                right.warning("Sai loài so với nguồn")
            else:
                right.warning("Đúng loài nhưng chưa khớp bệnh hoặc chưa đủ điểm")
            right.caption((record["credit"] if third else ("Viruses 2022 · Hình "+record["figure"] if fresh else "Ảnh DV Lightner"))+" · "+r["Cảnh báo"])
            right.link_button("Xem chú thích gốc",record["source"],key=f"source_{idx}")
    if fresh:
        st.subheader("Ảnh chưa thuộc nhãn dự đoán")
        st.caption("Chín ảnh thuộc năm nhóm đã dùng cho bản huấn luyện mở rộng riêng. Ảnh hiển vi bệnh phát sáng chỉ để tham khảo. Chưa có tập kiểm tra độc lập cho các nhóm này.")
        for row in all_rows:
            if row["role"]!="reference":
                continue
            a,b=st.columns([1,3])
            a.image(str(folder/row["file"]))
            b.write(labels[row["species"]]+" · "+{"SOFT":"Mềm vỏ kéo dài","LUM":"Bệnh phát sáng · ảnh hiển vi","EROSION":"Ăn mòn vỏ","VCMD":"Bệnh chết ẩn","FUS":"Nấm Fusarium","TPD":"Hậu ấu trùng trong suốt"}[row["label"]])
            b.markdown(f"[Xem hình {row['figure']} trong nguồn]({row['source']})")
    st.link_button("Xem sáu ảnh NACA" if fresh else "Xem lượt thử mới", "http://127.0.0.1:8501/?xem="+("kiem-tra-naca" if fresh else "kiem-tra-moi"))
    st.link_button("Về trang phân tích","http://127.0.0.1:8501/")

if st.query_params.get("xem") in ("kiem-tra-naca","kiem-tra-moi","kiem-tra-03","kiem-tra-04","kiem-tra-05","kiem-tra-06","kiem-tra-07"):
    replay_naca()
    st.stop()

demo_d2 = st.query_params.get("xem") == "demo-tom-the"

if demo_d2 and not st.session_state.get("demo_d2_initialized"):
    st.session_state["main_navigation"] = "🔬 Phân tích ảnh"
    st.session_state["analysis_dataset"] = EXTERNAL_DATASET
    st.session_state["demo_d2_initialized"] = True

if st.query_params.get("xem") == "doi-chieu-d2" and not st.session_state.get("d2_link_opened"):
    st.session_state["main_navigation"] = "📈 Hiệu năng"
    st.session_state["d2_link_opened"] = True

analysis_area, tools_area, knowledge_area, metrics_tab = st.tabs(
    ["🔬 Phân tích ảnh", "🧰 Công cụ", "📚 Kiến thức & nguồn", "📈 Hiệu năng"],
    on_change="rerun", key="main_navigation"
)
analysis_result_label = "02 · Kết quả"
if st.session_state.pop("open_analysis_results", False):
    st.session_state["analysis_navigation"] = analysis_result_label
with analysis_area:
    input_tab, result_tab, pixel_tab = st.tabs(
        ["01 · Chọn ảnh", analysis_result_label, "03 · Phân tích điểm ảnh"],
        on_change="rerun", key="analysis_navigation",
    )
with tools_area:
    compare_tab, diary_tab, case_tab = st.tabs(
        ["So sánh 5 mô hình", "Nhật ký ao", "Hồ sơ ca"]
    )
with knowledge_area:
    disease_tab, tiger_tab, source_tab, signs_tab, guide_tab = st.tabs(
        ["Bệnh trên tôm thẻ", "Bệnh trên tôm sú", "Nguồn & kiểm toán", "Hình tham khảo", "Hướng dẫn"],
        on_change="rerun", key="knowledge_navigation"
    )

image = None
batch_signature = None
with input_tab:
    left, right = st.columns([1, 1], gap="large")
    with left.container(border=True):
        st.markdown("## Nhận diện tôm")
        ai_mode = not st.toggle("Chọn bộ dữ liệu thủ công", value=demo_d2, help="Bật để chọn D1, D2 hoặc D3 theo cách thủ công.")
        if ai_mode:
            scope, revision, selected_ids, run_models = available_ids[0], "refined", [], {}
            st.caption("Tải ảnh lên để tự nhận diện loài và xem kết quả ngay.")
        else:
            st.markdown("## Chọn bộ dữ liệu")
            scope = st.selectbox(
                "Bộ dữ liệu", available_ids, key="analysis_dataset",
                format_func=lambda key: DATASETS[key]["title"],
                help="Chọn nhóm dữ liệu phù hợp với ảnh cần phân tích.",
            )
            requested_datasets = (scope,)
            if scope == EXTERNAL_DATASET:
                st.caption("D2 · EfficientNet-B0 · Đợt 12 · 122 ảnh học, 21 ảnh chọn mô hình, 30 ảnh kiểm tra.")
            st.caption(DATASETS[scope]["species"])
            st.markdown("**Nhóm dấu hiệu có thể đối chiếu:** " + DATASETS[scope]["classes"])
            with st.expander("Nguồn dữ liệu và phạm vi nhãn"):
                for dataset in requested_datasets:
                    if dataset not in registry:
                        continue
                    source_url = registry[dataset]["source_url"]
                    if dataset == EXTERNAL_DATASET:
                        source_url = source_url.removesuffix("/dataset/5")
                    st.markdown(f"[{ANALYSIS_SOURCE_NAMES[dataset]}]({source_url})")
                    st.caption(DATASETS[dataset]["species"])
                    st.write(DATASETS[dataset]["classes"])
                if scope == "shrimp_web_curated":
                    st.caption("Nhãn D3 dựa trên vùng đốm trắng được chú thích trong tệp COCO.")
            revision = "refined"
            recommended_models, recommendation_reasons = {}, {}
            for dataset in available_ids:
                candidates = [m for m in STUDY_MODEL_IDS if m != PROBE_ID and model_file(dataset, m, revision).is_file()]
                extra_reports = {}
                if PROBE_ID in STUDY_MODEL_IDS and model_file(dataset, PROBE_ID, revision).is_file():
                    candidates.append(PROBE_ID)
                    extra_reports[PROBE_ID] = model_report_path(dataset, PROBE_ID, revision)
                recommended_models[dataset], recommendation_reasons[dataset] = recommend_model(cnn_model_root(dataset, candidates[0], revision), dataset, candidates, extra_reports)
                override = RELEASE.get("dataset_overrides", {}).get(dataset, {}) if revision == "refined" else {}
                if override.get("default_model") in candidates:
                    recommended_models[dataset] = override["default_model"]
                    recommendation_reasons[dataset] = "reviewed_research_release"
            run_models = {
                dataset: recommended_models[dataset]
                for dataset in requested_datasets
                if recommended_models.get(dataset)
            }
            selected_ids = list(run_models)
            if selected_ids and scope != EXTERNAL_DATASET:
                chosen_model = run_models[scope]
                st.caption("Mô hình tự động: " + MODEL_NAMES[chosen_model])
                if analysis_area.open and torch.cuda.is_available():
                    warm_path = model_file(scope, chosen_model, revision)
                    meta = warm_path.stat()
                    pending_predictor(str(warm_path), meta.st_mtime_ns, meta.st_size, "cuda")
                    st.caption("GPU · " + torch.cuda.get_device_name(0) + "  ·  Phân tích trên máy")

                reason = recommendation_reasons[scope]
                if reason == "fallback_no_validation":
                    st.caption("Dùng mô hình dự phòng vì chưa có báo cáo validation phù hợp.")
                elif reason == "reviewed_research_release":
                    with st.expander("Căn cứ chọn mô hình"):
                        st.caption(RELEASE["dataset_overrides"][scope]["reason_vi"])
            missing_sources = [ANALYSIS_SOURCE_NAMES[key] for key in requested_datasets if key not in run_models]
            if missing_sources:
                st.warning("Chưa có mô hình sẵn sàng cho: " + ", ".join(missing_sources))
        st.markdown('<div class="section-kicker" style="margin-top:1.3rem">Bước 02 · Ảnh đầu vào</div><h2 class="section-title">Tải ảnh tôm</h2>', unsafe_allow_html=True)
        direct_upload = st.query_params.get("tai_anh") == "truc_tiep"
        upload_generation = st.session_state.setdefault("analysis_upload_generation", 0)
        force_d2 = not ai_mode and scope == EXTERNAL_DATASET
        if force_d2:
            ai_mode = True
        if direct_upload:
            direct_file = direct_image_upload(key=f"direct_shrimp_image_{upload_generation}")
            uploads = [direct_file] if direct_file is not None else []
        else:
            uploads = st.file_uploader(
                "Ảnh tôm cần phân tích", type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
                accept_multiple_files=True, max_upload_size=12,
                key=f"analysis_upload_{upload_generation}",
            )
        demo_sample = ROOT / "data/versions/D2_ra_soat_2026-12-01/test/D4_IMNV/0705d0fc2c5aa691a832b163.jpg"
        using_demo_image = demo_d2 and scope == EXTERNAL_DATASET and not uploads and demo_sample.is_file()
        if using_demo_image:
            sample = io.BytesIO(demo_sample.read_bytes())
            sample.name = "Ảnh test D2 · nhãn nguồn IMNV.jpg"
            uploads = [sample]
            st.caption("Đang dùng ảnh kiểm thử D2 có nhãn nguồn IMNV. Tải ảnh của bạn để thay ảnh mẫu.")
        if uploads and not using_demo_image:
            st.button("Xóa tất cả ảnh", on_click=clear_analysis_uploads,
                      help="Bỏ các ảnh đang chọn và kết quả của lượt này. Hồ sơ đã lưu vẫn có trong Công cụ.")
        st.caption("Chọn tối đa 12 ảnh, mỗi ảnh tối đa 12 MB. Hỗ trợ JPG, PNG, WEBP, BMP và TIFF.")
        if direct_upload:
            st.caption("Cách tải dự phòng hỗ trợ từng ảnh.")
            if direct_file is not None:
                st.success(f"Đã nhận ảnh: {direct_file.name}")
            st.markdown("[Quay lại cách tải ảnh thông thường](?)")
        elif not uploads:
            st.markdown("[Không tải được ảnh? Dùng cách dự phòng](?tai_anh=truc_tiep)")
        auto_save = False
        if len(uploads) <= 1 and not using_demo_image:
            auto_save = st.toggle("Tự lưu khi có dự đoán", value=True)
            st.caption("Lưu ảnh thu nhỏ, kết quả và phiếu HTML trên ổ D. Xem lại trong Công cụ → Hồ sơ ca; ảnh mới được phân tích tự động.")
    with right.container(border=True):
        st.markdown('<div class="section-kicker">Bước 03 · Phân tích</div><h2 class="section-title">Xem trước &amp; bắt đầu</h2><p class="section-subtitle">Kiểm tra ảnh đã chọn rồi chạy mô hình. Kết quả sẽ xuất hiện trong tab kế bên.</p>', unsafe_allow_html=True)
        st.markdown('<div class="panel"><b>Gợi ý thao tác</b><p>Ảnh nên thấy rõ phần đầu, mang, vỏ và đuôi. Ưu tiên một con trên nền đơn sắc.</p></div>', unsafe_allow_html=True)
        if not uploads:
            st.info("Tải một hoặc nhiều ảnh ở ô bên trái để bắt đầu.")
        elif len(uploads) > 12:
            st.warning("Chỉ chọn tối đa 12 ảnh mỗi lần.")
        elif ai_mode:
            import uuid
            files = [(u.name,u.getvalue()) for u in uploads]
            identity = tuple(("loai14-d2-v12",force_d2,name,hashlib.sha256(content).hexdigest()) for name,content in files)
            if len(files)==1:
                raw=files[0][1]
                try:
                    image=read_image(raw)
                    st.image(image,width="stretch")
                except (ValueError,OSError,Image.DecompressionBombError):
                    st.warning("Ảnh không đọc được.")
            else:
                st.write(f"Đã chọn {len(files)} ảnh. Mỗi ảnh sẽ có kết quả riêng.")
            previous = st.session_state.get("ai_scans")
            if not previous or previous[0] != identity or st.button("Phân tích lại",type="primary",width="stretch"):
                scanned=[]
                with st.spinner("Đang phân tích ảnh…"):
                    for name,content in files:
                        try:
                            decoded = read_image(content)
                            query,guess=(True,EXTERNAL_DATASET) if force_d2 else ai_scan(decoded)
                        except (ValueError, OSError, Image.DecompressionBombError):
                            query,guess=None,None
                        except Exception:
                            import logging
                            logging.exception("AI species analysis failed")
                            query,guess=None,None
                        scanned.append((name,content,query,guess))
                st.session_state["ai_scans"]=(identity,scanned,uuid.uuid4().hex,auto_save)
                st.session_state["open_analysis_results"]=True
                st.rerun()
        elif len(uploads) > 1:
            st.write(f"Đã chọn {len(uploads)} ảnh.")
            st.caption("Kết quả từng ảnh có thể lưu thành CSV trong tab Kết quả.")
            for number, file in enumerate(uploads, start=1):
                st.text(f"{number}. {file.name}")
            batch_inputs = [(file.name, file.getvalue()) for file in uploads]
            batch_paths = {key: model_file(key, run_models[key], revision) for key in selected_ids}
            batch_signature = (
                revision, scope,
                tuple((key, run_models[key], path.stat().st_mtime_ns) for key, path in batch_paths.items()),
                tuple((name, hashlib.sha256(content).hexdigest()) for name, content in batch_inputs),
                "full_results",
            )
            if st.button("Phân tích nhiều ảnh", type="primary", width="stretch", disabled=not run_models):
                rows_by_dataset, details_by_dataset, issues = {}, {}, []
                with st.spinner("Đang phân tích lần lượt các ảnh..."):
                    for key, path in batch_paths.items():
                        rows, dataset_issues, details = predict_batch(batch_inputs, key, run_models[key], path, revision)
                        rows_by_dataset[key], details_by_dataset[key] = rows, details
                        issues.extend(dataset_issues)
                st.session_state["batch_result"] = (batch_signature, rows_by_dataset, list(dict.fromkeys(issues)), details_by_dataset)
                if any(rows_by_dataset.values()):
                    st.session_state["open_analysis_results"] = True
                    st.rerun()
                for issue in dict.fromkeys(issues):
                    st.warning(issue)
            batch_saved = st.session_state.get("batch_result")
            if batch_saved and batch_saved[0] == batch_signature:
                st.caption("Mở tab 02 · Kết quả để xem dự đoán theo từng ảnh.")
        else:
            upload = uploads[0]
            try:
                raw = upload.getvalue()
                image = read_image(raw)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
                st.error("Không đọc được nội dung ảnh. Hãy mở ảnh và xuất lại thành JPG/PNG, rồi tải lại. Đổi đuôi tên file không chuyển được định dạng.")
                with st.expander("Chi tiết lỗi đọc ảnh"):
                    st.code(str(error))
            else:
                st.success(f"Đã nhận ảnh: {upload.name} · {len(raw) / 1024:.1f} KB · {image.width} × {image.height} px")
                st.image(image, caption="Ảnh bạn đã chọn", width="stretch")
                quality = assess_image_quality(image)
                st.markdown("#### Kiểm tra chất lượng ảnh")
                st.caption(f"{quality['width']} × {quality['height']} px · Độ sáng trung bình {quality['brightness']:.0%} · Tương phản {quality['contrast']:.0%}")
                if quality["warnings"]:
                    for warning in quality["warnings"]:
                        st.warning(warning)
                else:
                    st.success(quality["status"])
                st.caption("Đây là kiểm tra kỹ thuật ảnh, không đánh giá tôm có bệnh hay không.")
                paths = {key: model_file(key, run_models[key], revision) for key in selected_ids}
                signature = (revision, scope, tuple((key, run_models[key], paths[key].stat().st_mtime_ns) for key in selected_ids), hashlib.sha256(raw).hexdigest())
                analyze_clicked = st.button("Phân tích dấu hiệu", type="primary", width="stretch", disabled=not run_models)
                run_demo_sample = using_demo_image and run_models and st.session_state.get("demo_d2_signature") != signature
                if analyze_clicked or run_demo_sample:
                    if using_demo_image:
                        st.session_state["demo_d2_signature"] = signature
                    lookup_id = uuid.uuid4().hex
                    st.session_state["lookup_cases"] = {}
                    st.session_state["lookup_save_errors"] = {}
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    results, errors = {}, {}
                    with st.spinner("Đang phân tích từng bộ và tạo bản đồ nhiệt..."):
                        for key in selected_ids:
                            path = paths[key]
                            try:
                                stat = path.stat()
                                with inference_lock():
                                    predictor = cached_predictor(str(path), stat.st_mtime_ns, stat.st_size, device)
                                    results[key] = analyze_image(image, predictor, torch.device(device), key, run_models[key], revision)
                                    del predictor
                            except Exception as error:
                                errors[key] = str(error)
                    st.session_state["shrimp_result"] = (signature, results, errors)
                    if auto_save:
                        for key, result in results.items():
                            try:
                                record = save_case(
                                    image=image, overlay=result.get("overlay"),
                                    image_name=upload.name, image_sha256=hashlib.sha256(raw).hexdigest(),
                                    result=result, dataset_id=key, dataset_name=DATASETS[key]["title"],
                                    dataset_source_url=registry[key].get("source_url", ""),
                                    model_id=run_models[key], model_name=MODEL_NAMES.get(run_models[key], run_models[key]),
                                    revision=revision, checkpoint_path=paths[key], image_quality=quality,
                                    pond_code="Chưa nhập", sample_code="TC-" + lookup_id[:12],
                                    species_recorded=DATASET_SPECIES.get(scope, "Chưa xác định"), lookup_id=lookup_id, save_mode="automatic",
                                )
                                st.session_state["lookup_cases"][key] = record["case_id"]
                            except (OSError, ValueError, KeyError) as error:
                                st.session_state["lookup_save_errors"][key] = str(error)
                        if st.session_state["lookup_cases"]:
                            st.success(f"Đã tự lưu {len(st.session_state['lookup_cases'])} hồ sơ của lượt tra cứu này trên ổ D.")
                        if st.session_state["lookup_save_errors"]:
                            st.warning("Có kết quả chưa lưu được. Mở Kết quả để xem lỗi và thử lưu lại.")
                    if results:
                        st.session_state["open_analysis_results"] = True
                        st.rerun()
                    for key, error in errors.items():
                        st.error(f"Không thể phân tích {ANALYSIS_SOURCE_NAMES[key]}: {error}")
                saved = st.session_state.get("shrimp_result")
                if saved and saved[0] == signature:
                    st.caption("Kết quả của ảnh và lựa chọn hiện tại đã sẵn sàng trong tab Kết quả.")

with result_tab:
    st.subheader("Kết quả phân tích")
    if using_demo_image:
        st.caption("Ảnh minh họa lấy từ tập kiểm thử D2. Nhãn nguồn của ảnh là IMNV.")

    saved = st.session_state.get("shrimp_result")
    if ai_mode:
        scans=st.session_state.get("ai_scans")
        if scans and 0<len(uploads)<=12 and scans[0]==identity:
            ai_display(*scans[1:], manual_dataset=force_d2)
        else:
            st.info("Tải ảnh ở bước Chọn ảnh để tự động xem kết quả.")
    elif not selected_ids:
        st.info("Hãy chọn bộ dữ liệu có mô hình sẵn sàng.")
    elif batch_signature is not None:
        batch_saved = st.session_state.get("batch_result")
        if not batch_saved or batch_saved[0] != batch_signature:
            st.info("Nhấn Phân tích nhiều ảnh trong tab 01 · Chọn ảnh để xem kết quả.")
        else:
            _, rows_by_dataset, issues, details_by_dataset = batch_saved
            for issue in issues:
                st.warning(issue)
            if len(selected_ids) == 1:
                key = selected_ids[0]
                render_batch_results(batch_inputs, key, rows_by_dataset[key], details_by_dataset[key], batch_signature)
            else:
                tabs = st.tabs([ANALYSIS_SOURCE_NAMES[key] for key in selected_ids])
                for tab, key in zip(tabs, selected_ids):
                    with tab:
                        render_batch_results(batch_inputs, key, rows_by_dataset[key], details_by_dataset[key], batch_signature)
    elif image is None or not saved or saved[0] != signature:
        st.info("Tải ảnh và nhấn nút phân tích trong tab 01 · Chọn ảnh.")
    else:
        _, results, errors = saved
        tabs = st.tabs([ANALYSIS_SOURCE_NAMES[key] for key in selected_ids])
        for tab, key in zip(tabs, selected_ids):
            with tab.container(border=True):
                if key in errors:
                    st.error(f"Không thể phân tích bộ này: {errors[key]}")
                elif key in results:
                    render_result(key, results[key], image)
                    existing_case_id = st.session_state.get("lookup_cases", {}).get(key)
                    if existing_case_id:
                        st.success(f"Đã lưu nhật ký · Hồ sơ {existing_case_id[:8]}. Xem lại trong Công cụ → Hồ sơ ca.")
                    save_error = st.session_state.get("lookup_save_errors", {}).get(key)
                    if save_error:
                        st.warning(f"Chưa tự lưu được hồ sơ: {save_error}")
                    with st.expander("Lưu hồ sơ quan sát và phiếu in trên ổ D"):
                        st.caption("Bổ sung mã ao, mã mẫu và ghi chú cho hồ sơ đã tự lưu. Nếu tắt tự lưu, dùng nút bên dưới để tạo hồ sơ.")
                        with st.form(f"case_form_{key}"):
                            pond_col, sample_col, species_col = st.columns(3)
                            pond_code = pond_col.text_input("Mã ao *", placeholder="Ví dụ: A01", key=f"case_pond_{key}")
                            sample_code = sample_col.text_input("Mã mẫu *", placeholder="Ví dụ: M001", key=f"case_sample_{key}")
                            species_choices = ["Tôm sú", "Tôm thẻ", "Chưa xác định"]
                            species_recorded = species_col.selectbox(
                                "Loài do bạn quan sát", species_choices,
                                index=species_choices.index(DATASET_SPECIES.get(scope, "Chưa xác định")),
                                key=f"case_species_{key}",
                            )
                            observation_note = st.text_area(
                                "Ghi chú quan sát", placeholder="Dấu hiệu nhìn thấy, điều kiện chụp, thông tin cần theo dõi...",
                                key=f"case_note_{key}",
                            )
                            submit_case = st.form_submit_button("Cập nhật hồ sơ đã lưu" if existing_case_id else "Lưu hồ sơ và tạo phiếu HTML", type="primary")
                        if submit_case:
                            try:
                                with st.spinner("Đang lưu ảnh, kết quả và dấu vết mô hình trên ổ D..."):
                                    if existing_case_id:
                                        record = update_observation(
                                            existing_case_id, pond_code=pond_code, sample_code=sample_code,
                                            species_recorded=species_recorded, observation_note=observation_note,
                                        )
                                    else:
                                        record = save_case(
                                            image=image, overlay=results[key].get("overlay"),
                                            image_name=upload.name, image_sha256=hashlib.sha256(raw).hexdigest(),
                                            result=results[key], dataset_id=key, dataset_name=DATASETS[key]["title"],
                                            dataset_source_url=registry[key].get("source_url", ""),
                                            model_id=run_models[key], model_name=MODEL_NAMES.get(run_models[key], run_models[key]),
                                            revision=revision, checkpoint_path=paths[key],
                                            image_quality=assess_image_quality(image), pond_code=pond_code,
                                            sample_code=sample_code, species_recorded=species_recorded,
                                            observation_note=observation_note,
                                        )
                                    st.session_state.setdefault("lookup_cases", {})[key] = record["case_id"]
                                    st.session_state.get("lookup_save_errors", {}).pop(key, None)
                            except (OSError, ValueError, KeyError) as error:
                                st.error(f"Không lưu được hồ sơ: {error}")
                            else:
                                st.success("Đã lưu hồ sơ " + record["case_id"][:8] + ". Mở Công cụ → Hồ sơ ca để xem và rà soát.")
                                st.code(str(CASE_ROOT / record["case_id"] / "report.html"), language=None)
        st.markdown("#### Bước tiếp theo")
        st.write("Quan sát thêm nhiều con trong ao, ghi nhận dấu hiệu và liên hệ cán bộ thủy sản hoặc thú y thủy sản khi nghi có bệnh. Xét nghiệm phù hợp giúp xác nhận nguyên nhân.")

if tools_area.open:
    with compare_tab:
        st.subheader("So sánh năm mô hình trên cùng một ảnh")
        st.caption("Chọn nguồn ảnh để xem điểm của từng bệnh hoặc trạng thái mà các mô hình đã học từ nguồn đó.")
        reference_report = REPORT_ROOT / "doi_chieu_4_mo_hinh_2026-11-30" / "ket_qua.json"
        reference_checks = []
        if reference_report.is_file():
            reference_checks = json.loads(reference_report.read_text(encoding="utf-8"))
        compare_upload = st.file_uploader(
            "Tải ảnh để so sánh 5 mô hình", type=["jpg", "jpeg", "png"], key="compare_image",
            help="Tải ảnh ngay tại đây; nếu để trống, ứng dụng dùng ảnh đã chọn ở Phân tích ảnh.",
        )
        compare_image = image
        compare_raw = raw if image is not None else None
        if compare_upload is not None:
            try:
                compare_raw = compare_upload.getvalue()
                if len(compare_raw) > 12 * 1024 * 1024:
                    raise ValueError("Ảnh vượt 12 MB. Hãy chọn ảnh nhỏ hơn.")
                compare_image = read_image(compare_raw)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                compare_image, compare_raw = None, None
                st.error("Không đọc được ảnh so sánh hoặc ảnh vượt 12 MB. Hãy chọn JPG/PNG hợp lệ.")
        elif compare_image is not None:
            st.caption("Đang dùng ảnh đã chọn ở Phân tích ảnh. Tải ảnh mới phía trên để thay thế.")
        if compare_image is None:
            st.info("Tải ảnh tại ô phía trên để bật chức năng so sánh. Không cần sang trang Phân tích ảnh.")
        else:
            st.image(compare_image, caption="Ảnh dùng chung cho năm mô hình", width=360)
            # Keep the same default branch as the single-image result, without changing manual overrides.
            comparison_default = scope
            previous_scan = st.session_state.get("ai_scans")
            if ai_mode and compare_upload is None and previous_scan and len(previous_scan[1]) == 1:
                _, analyzed_raw, query, suggested = previous_scan[1][0]
                if analyzed_raw == compare_raw and query is not None:
                    branch = suggested or auto_species(query)[0]
                    if branch in available_ids:
                        comparison_default = branch
            comparison_key = "compare_for_" + comparison_default + "_" + hashlib.sha256(compare_raw).hexdigest()
            compare_dataset = st.selectbox("Bộ dữ liệu để so sánh", available_ids, index=available_ids.index(comparison_default), key=comparison_key,
                                           format_func=lambda key: DATASETS[key]["title"])
            st.caption(DATASETS[compare_dataset]["classes"])
            compare_models = [model for model in STUDY_MODEL_IDS if model_file(compare_dataset, model, revision).is_file()]
            if len(compare_models) < len(STUDY_MODEL_IDS):
                st.warning(f"{len(compare_models)}/{len(STUDY_MODEL_IDS)} mô hình sẵn sàng cho nguồn này.")
            compare_signature = (revision, compare_dataset, hashlib.sha256(compare_raw).hexdigest(),
                                 tuple((model, model_file(compare_dataset, model, revision).stat().st_mtime_ns)
                                       for model in compare_models))
            if st.button("Chạy so sánh 5 mô hình", type="primary", disabled=not compare_models):
                rows, failures = [], []
                rankings, winners = {}, Counter()
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                with st.spinner("Đang chạy từng mô hình trên cùng ảnh..."):
                    for model in compare_models:
                        path = model_file(compare_dataset, model, revision)
                        try:
                            stat = path.stat()
                            with inference_lock():
                                predictor = cached_predictor(str(path), stat.st_mtime_ns, stat.st_size, str(device))
                                prediction = (predict_probe(compare_image, predictor, device) if model == PROBE_ID
                                              else predict_loaded(compare_image, predictor, device))
                                del predictor
                            ranking = prediction["probabilities"]
                            accuracy = test_accuracy(compare_dataset, model, revision)
                            rows.append({
                                "Mô hình": MODEL_NAMES[model],
                                "Nhãn dự đoán": label_name(prediction["prediction"]),
                                "Điểm nhãn (%)": round(prediction["confidence"] * 100, 2),
                                "Chênh 2 nhãn (điểm %)": round((ranking[0][1] - ranking[1][1]) * 100, 1),
                                "Độ đúng test (%)": round(accuracy * 100, 2) if accuracy is not None else None,
                            })
                            rankings[MODEL_NAMES[model]] = dict(ranking)
                            winners[prediction["prediction"]] += 1
                        except Exception as error:
                            failures.append(f"{MODEL_NAMES[model]}: {error}")
                st.session_state["comparison_result"] = (compare_signature, rows, failures, rankings, winners)
            comparison = st.session_state.get("comparison_result")
            if comparison and comparison[0] == compare_signature:
                _, rows, failures, rankings, winners = comparison
                if rows:
                    summary = comparison_score_table(rankings, winners)
                    st.subheader("Điểm theo từng bệnh hoặc trạng thái")
                    ranked = summary.dropna(subset=["Điểm trung bình (%)"])
                    if not ranked.empty:
                        top_score = ranked.iloc[0]["Điểm trung bình (%)"]
                        top_labels = ranked.loc[ranked["Điểm trung bình (%)"].eq(top_score), "Bệnh / trạng thái"]
                        reference = next((item for item in reference_checks
                                          if item.get("source_label_id") and item["dataset"] == compare_dataset
                                          and item["sha256"] == compare_signature[2]), None)
                        if reference:
                            st.markdown(f"**Bệnh theo chú thích nguồn:** {reference['source_label']}. [Xem chú thích gốc]({reference['source']})")
                            source_label = label_name(reference["source_label_id"])
                            if source_label not in top_labels.values:
                                st.warning("Dự đoán trên ảnh mẫu này khác chú thích gốc. Ưu tiên nhãn nguồn khi đối chiếu ảnh mẫu.")
                            elif len(top_labels) == 1:
                                st.success("Nhãn đứng đầu khớp chú thích gốc của ảnh mẫu.")
                        st.metric("Nhãn có điểm trung bình cao nhất", f"{top_score:.2f}%")
                        st.write("**" + " · ".join(top_labels) + "**")
                        if len(rankings) > 1 and max(winners.values()) < len(rankings):
                            st.info("Các mô hình xếp đầu những nhãn khác nhau. Hãy xem điểm từng bệnh và từng mô hình trong bảng bên dưới.")
                    point_columns = {name: "{:.2f}%" for name in [*rankings, "Điểm trung bình (%)"]}
                    st.dataframe(summary.style.format(point_columns, na_rep="—"), hide_index=True, width="stretch")
                    st.caption(f"Điểm trung bình dùng {len(rankings)} mô hình chạy thành công trên cùng nguồn. Dấu — nghĩa là thiếu điểm. Bảng chỉ có các nhãn đã học và điểm chỉ dùng để đối chiếu dự đoán từ ảnh.")
                    st.markdown("#### Nhãn đứng đầu của từng mô hình")
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                    if st.button("Lưu bảng so sánh vào ổ D"):
                        path = save_report_csv(summary.round(2).to_dict("records"), report_filename("so_sanh_mo_hinh", compare_signature))
                        st.success(f"Đã lưu: {path}")
                for failure in failures:
                    st.warning(failure)

    with diary_tab:
        st.subheader("Nhật ký quan sát ao")
        st.info("Ghi lại số tôm quan sát và dấu hiệu nhìn thấy theo ngày. Đây là dữ liệu do bạn nhập, không được đưa vào huấn luyện và không tự chẩn đoán nguyên nhân.")
        with st.form("pond_diary_form", clear_on_submit=True):
            pond_col, date_col, species_col = st.columns(3)
            pond_name = pond_col.text_input("Mã ao", placeholder="Ví dụ: A01")
            observed_date = date_col.date_input("Ngày quan sát")
            pond_species = species_col.selectbox("Loài đang nuôi", ["Tôm sú", "Tôm thẻ"])
            count_col, abnormal_col = st.columns(2)
            observed_count = count_col.number_input("Số con đã quan sát", min_value=0, step=1)
            abnormal_count = abnormal_col.number_input("Số con có dấu hiệu bất thường", min_value=0, step=1)
            visible_signs = st.multiselect("Dấu hiệu tự quan sát", ["Mang sẫm màu", "Đốm trắng trên vỏ", "Vùng đầu đổi màu", "Khác"])
            diary_note = st.text_area("Ghi chú", placeholder="Điều kiện chụp ảnh, thay đổi trong ao, thông tin cần theo dõi...")
            save_diary = st.form_submit_button("Lưu vào nhật ký trên ổ D", type="primary")
        if save_diary:
            if not pond_name.strip() or observed_count == 0 or abnormal_count > observed_count:
                st.error("Nhập mã ao, số con quan sát lớn hơn 0 và số con bất thường không vượt tổng số đã quan sát.")
            else:
                append_pond_entry({
                    "Ngày": observed_date.isoformat(), "Mã ao": pond_name.strip(), "Loài": pond_species,
                    "Số con quan sát": int(observed_count), "Số con bất thường": int(abnormal_count),
                    "Tỷ lệ bất thường (%)": round(abnormal_count / observed_count * 100, 1),
                    "Dấu hiệu quan sát": "; ".join(visible_signs), "Ghi chú": diary_note.strip(),
                })
                st.success(f"Đã lưu nhật ký tại {POND_DIARY}")
        if POND_DIARY.is_file():
            history = pd.read_csv(POND_DIARY, encoding="utf-8-sig")
            st.dataframe(history.sort_values("Ngày", ascending=False), hide_index=True, width="stretch")
            pond_filter = st.selectbox("Xem xu hướng của ao", sorted(history["Mã ao"].dropna().unique()))
            trend = history[history["Mã ao"] == pond_filter].groupby("Ngày", as_index=True)["Tỷ lệ bất thường (%)"].mean()
            st.bar_chart(trend, color="#47dfbd")
            st.caption("Tỷ lệ trên biểu đồ chỉ là số con có dấu hiệu theo quan sát đã nhập, không phải tỷ lệ mắc bệnh được xét nghiệm.")

    with case_tab:
        st.markdown('<div class="section-kicker">Theo dõi và truy xuất</div><h2 class="section-title">Hồ sơ ca quan sát</h2><p class="section-subtitle">Mỗi hồ sơ lưu ảnh thu nhỏ, dự đoán, phiên bản mô hình và phiếu HTML có thể mở để in. Dữ liệu nằm trong thư mục reports/casebook trên ổ D.</p>', unsafe_allow_html=True)
        delete_notice = st.session_state.pop("case_delete_notice", None)
        if delete_notice:
            if delete_notice["deleted_count"]:
                st.success(f"Đã xóa {delete_notice['deleted_count']} hồ sơ cùng ảnh và phiếu kết quả.")
            for failed_case_id, message in delete_notice["errors"].items():
                st.error(f"Không xóa hết hồ sơ {failed_case_id[:8]}: {message}. Kiểm tra thư mục hồ sơ trước khi thử lại.")
        cases = list_cases()
        if not cases:
            st.info("Chưa có hồ sơ. Bật “Tự lưu khi có dự đoán” rồi phân tích ảnh để lưu lượt tra cứu đầu tiên.")
        else:
            total_col, pending_col, lab_col, pond_col = st.columns(4)
            total_col.metric("Tổng hồ sơ", len(cases))
            pending_col.metric("Chưa rà soát", sum(item["review_status"] == "Chưa rà soát" for item in cases))
            lab_col.metric("Đề nghị xét nghiệm", sum(item["review_status"] == "Đề nghị xét nghiệm" for item in cases))
            pond_col.metric("Số ao", len({item["pond_code"] for item in cases if item["pond_code"] != "Chưa nhập"}))
            demo_count = sum(item["pond_code"].startswith("DEMO-") for item in cases)
            if demo_count:
                st.caption(f"Có {demo_count} hồ sơ DEMO từ ảnh kiểm thử D1 để trình bày giao diện; đây không phải dữ liệu ao thực tế.")
            filter_col, status_col, query_col = st.columns([1, 1, 1.4], gap="large")
            pond_filter = filter_col.selectbox("Lọc mã ao", ["Tất cả"] + sorted({item["pond_code"] for item in cases}))
            status_filter = status_col.selectbox("Lọc trạng thái", ["Tất cả"] + list(REVIEW_STATUSES))
            sample_query = query_col.text_input("Tìm mã mẫu", placeholder="Nhập một phần mã mẫu")
            filtered_cases = [item for item in cases
                              if (pond_filter == "Tất cả" or item["pond_code"] == pond_filter)
                              and (status_filter == "Tất cả" or item["review_status"] == status_filter)
                              and sample_query.casefold().strip() in item["sample_code"].casefold()]
            st.caption(f"{len(filtered_cases)} hồ sơ phù hợp. Bộ lọc chỉ hỗ trợ tra cứu, không suy ra tỷ lệ bệnh trong ao.")
            if not filtered_cases:
                st.info("Không có hồ sơ phù hợp với bộ lọc.")
            else:
                rows = [{
                    "Thời gian": item["created_at"], "Mã ao": item["pond_code"],
                    "Mã mẫu": item["sample_code"], "Lượt tra cứu": item.get("lookup_id", ""), "Loài khai báo": item["species_recorded"],
                    "Bộ ảnh": item["dataset_name"], "Nhãn mô hình": item["prediction_name"],
                    "Điểm mô hình (%)": round(item["confidence"] * 100, 2),
                    "Trạng thái": item["review_status"], "Mã hồ sơ": item["case_id"][:8],
                } for item in filtered_cases]
                st.info("Tích ô Xem kết quả ở đầu mỗi dòng để xem kết quả, ảnh gốc và ảnh phân tích bên dưới. Có thể chọn nhiều hồ sơ; ô Chọn xóa là thao tác riêng.")
                viewed_case_ids = render_case_table(filtered_cases)
                if st.button("Lưu danh sách đang lọc thành CSV trên ổ D"):
                    csv_path = save_report_csv(rows, report_filename("danh_sach_ho_so", [item["case_id"] for item in filtered_cases]))
                    st.success(f"Đã lưu: {csv_path}")
                case_ids = [item["case_id"] for item in filtered_cases]
                if viewed_case_ids:
                    st.subheader(f"Kết quả và hình ảnh · {len(viewed_case_ids)} hồ sơ đã chọn")
                else:
                    selected_case_id = st.selectbox(
                        "Mở chi tiết hồ sơ", case_ids,
                        format_func=lambda case_id: next(
                            f"{item['sample_code']} · {item['pond_code']} · {item['created_at']} · {item['case_id'][:8]}"
                            for item in filtered_cases if item["case_id"] == case_id
                        ),
                    )
                    viewed_case_ids = [selected_case_id]
                for selected_case_id in viewed_case_ids:
                    selected_case = next(item for item in filtered_cases if item["case_id"] == selected_case_id)
                    case_dir = CASE_ROOT / selected_case_id
                    with st.container(border=True):
                        st.subheader(f"Mẫu {selected_case['sample_code']} · ao {selected_case['pond_code']}")
                        st.caption(f"Lưu lúc {selected_case['created_at']} · {selected_case['species_recorded']} do người dùng khai báo · {selected_case['review_status']}")
                        st.write(f"**Kết quả đã lưu:** {selected_case['prediction_name']} · **Điểm:** {selected_case['confidence']:.2%}")
                        st.caption("Điểm này không phải xác suất mắc bệnh đã xác nhận. Trạng thái rà soát do người dùng cập nhật, không thay kết quả xét nghiệm.")
                        photo_col, overlay_col = st.columns(2, gap="large")
                        with photo_col:
                            st.image(str(case_dir / selected_case["original_image"]), caption="Ảnh gốc đã kiểm tra", width="stretch")
                        with overlay_col:
                            if selected_case.get("overlay_image"):
                                st.image(str(case_dir / selected_case["overlay_image"]), caption="Ảnh phân tích · vùng ảnh hưởng của mô hình", width="stretch")
                            else:
                                st.info("Hồ sơ này không có bản đồ ảnh hưởng.")
                        render_action_guidance(selected_case["prediction"], selected_case.get("action_guidance"))
                        st.write("**Ghi chú quan sát:** " + (selected_case["observation_note"] or "Chưa có."))
                        st.write("**Ghi chú rà soát:** " + (selected_case["review_note"] or "Chưa có."))
                        st.code(str(case_dir / "report.html"), language=None)
                        st.caption("Mở file report.html bằng trình duyệt để xem hoặc in phiếu. File và ảnh nằm trên ổ D.")
                        with st.expander("Thông tin tái lập và lịch sử rà soát"):
                            st.write("**Bộ ảnh:** " + selected_case["dataset_name"])
                            st.write("**Mô hình:** " + selected_case["model_name"] + " · " + selected_case["revision"])
                            st.code("SHA-256 ảnh: " + selected_case["image_sha256"] + "\nSHA-256 checkpoint: " + selected_case["checkpoint_sha256"], language=None)
                            if selected_case["review_history"]:
                                st.dataframe(pd.DataFrame(selected_case["review_history"]), hide_index=True, width="stretch")
                        with st.form(f"review_form_{selected_case_id}"):
                            review_status = st.selectbox("Cập nhật trạng thái rà soát", REVIEW_STATUSES,
                                                         index=REVIEW_STATUSES.index(selected_case["review_status"]))
                            review_note = st.text_area("Ghi chú rà soát", value=selected_case["review_note"],
                                                       placeholder="Đã đối chiếu gì? Cần lấy mẫu xét nghiệm nào?")
                            save_review = st.form_submit_button("Lưu trạng thái trên ổ D", type="primary")
                        if save_review:
                            try:
                                update_review(selected_case_id, review_status, review_note)
                            except (OSError, ValueError, KeyError) as error:
                                st.error(f"Không cập nhật được hồ sơ: {error}")
                            else:
                                st.success("Đã lưu trạng thái và cập nhật phiếu HTML.")
                                st.rerun()

if knowledge_area.open and disease_tab.open:
    with disease_tab:
        from shrimp_ml.prediction_catalog import trained_rows, trained_filter
        trained=trained_rows(WHITELEG_DISEASES,EXTERNAL_DATASET)
        st.header("Tra cứu bệnh trên tôm thẻ chân trắng")
        st.caption("D2 · Ba nhãn bệnh đã huấn luyện. Nhãn khỏe hiển thị riêng trong kết quả phân tích.")
        disease_topic=trained_filter(st,"Tra cứu nhanh tôm thẻ",trained,"whiteleg_trained")
        disease_query=st.text_input("Tìm bệnh hoặc mã",placeholder="Đốm trắng, Taura, hoại tử cơ, WSSV, TSV, IMNV")
        matched_diseases=[r for r in trained if (not disease_topic or disease_topic==r["code"]) and matches_record(r,disease_query)]
        st.caption(f"Hiển thị {len(matched_diseases)}/{len(trained)} bệnh đã học.")
        if not matched_diseases:
            st.info("Không tìm thấy bệnh phù hợp. Thử mã hoặc tên khác.")
        for offset in range(0, len(matched_diseases), 2):
            for column, record in zip(st.columns(2, gap="large"), matched_diseases[offset:offset + 2]):
                with column.container(border=True):
                    st.markdown(f"#### {record['name']} · {record['code']}")
                    st.caption(record["group"] + " · " + ("Có nhãn tại nguồn D2 · chưa xác nhận tác nhân" if record["candidate_label"] else "Chỉ tra cứu, chưa có mô hình dự đoán riêng"))
                    st.write("**Điểm cần quan sát:** " + record["watch"])
                    if record.get("confirm"):
                        st.write("**Cần xác minh:** " + record["confirm"])
                    render_visual_guide(record["code"], "whiteleg")
                    render_disease_details(record["code"])
                    render_source_evidence(record, 'whiteleg')
        st.info("Dấu hiệu nhìn thấy chỉ giúp chọn bước kiểm tra tiếp theo. Cần cán bộ thủy sản và xét nghiệm phù hợp để xác nhận tác nhân, nhất là khi ảnh có nhiều con hoặc nhiều dấu hiệu.")

if knowledge_area.open and tiger_tab.open:
    with tiger_tab:
        render_tiger_catalog()

if knowledge_area.open and source_tab.open:
    with source_tab:
        render_source_audit()
        render_github_sources()
        st.markdown('<div class="section-kicker">Minh bạch dữ liệu</div><h2 class="section-title">Nguồn ảnh và kiểm toán</h2><p class="section-subtitle">Theo dõi nguồn nào đã dùng để huấn luyện và nguồn nào còn là ứng viên.</p>', unsafe_allow_html=True)
        for dataset_id in available_ids:
            info = DATASETS[dataset_id]
            with st.expander(info["title"] + " · Đã dùng trong demo"):
                st.write("**Loài:** " + info["species"])
                st.write("**Nhãn:** " + info["classes"])
                st.markdown(f"[Nguồn ảnh gốc]({registry[dataset_id]['source_url']})")
        verification_path = REPORT_ROOT / "kiem_tra_3_bo_du_lieu_2026-12-01.json"
        if verification_path.is_file():
            verification = json.loads(verification_path.read_text(encoding="utf-8"))
            st.subheader("Ba bộ dữ liệu đã chuẩn hóa")
            st.dataframe(pd.DataFrame([
                {"Bộ": DATASETS[key]["title"], "Train": entry["split_sizes"]["train"],
                 "Validation": entry["split_sizes"]["val"], "Test": entry["split_sizes"]["test"]}
                for key, entry in verification["datasets"].items() if key in available_ids
            ]), hide_index=True, width="stretch")
            st.caption("Ảnh JPEG/RGB, lưu và chia tập riêng theo từng nguồn. D2 và D3 dùng nhãn theo tài liệu nguồn.")
            st.caption("D2 có một ảnh nghi xung đột nhãn cần rà lại với tài liệu gốc. Chi tiết trong biên bản kiểm tra.")
            st.download_button("Tải biên bản kiểm tra ba bộ", verification_path.read_bytes(),
                               file_name=verification_path.name, mime="application/json")
        audit_path = REPORT_ROOT / "vanname_v5_audit.json"
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            st.markdown("### Nguồn D2 · Roboflow v5")
            st.caption("Bản export YOLOv8 gốc · CC BY 4.0 · IMNV, TSV, WSSV và nhóm gán nhãn khỏe. D2 sử dụng tập con đã kiểm tra, lưu riêng theo nguồn.")
            a, b, c, d = st.columns(4)
            a.metric("Ảnh nguồn khác tên", audit["unique_source_names"])
            b.metric("Ảnh trong export", audit["images_total"])
            c.metric("Ảnh nhiều nhãn", audit["image_label_status"].get("multiple", 0))
            d.metric("Cặp gần trùng qua tập", audit["near_or_exact_duplicates_across_splits"])
            st.warning("Ảnh export đã được tăng cường, có ảnh ghép/ảnh có chữ và có nhãn nhiều lớp. Nguồn không công bố quy trình xác nhận bệnh bằng xét nghiệm. Không dùng 603 ảnh như 603 cá thể độc lập hoặc xem điểm mô hình trên bộ này là độ đúng chẩn đoán.")
            st.write(f"Đối chiếu với {audit['reference_images_compared']:,} ảnh của các nguồn tham chiếu lúc kiểm toán: tìm thấy **{audit['near_or_exact_duplicates_vs_existing_datasets']} cặp gần trùng**, tương ứng **{audit['unique_candidate_sources_near_existing_datasets']} tên ảnh nguồn** cần rà bằng mắt.")
            st.markdown(f"[Trang dữ liệu Roboflow v5]({audit['source_url']})")
            st.code(str(resolve_project_reference(audit["archive_path"])), language=None)
            st.caption("SHA-256 ZIP: " + audit["archive_sha256"])
            external_audit_path = REPORT_ROOT / "whiteleg_external_source_audit.json"
            if external_audit_path.is_file():
                external_audit = json.loads(external_audit_path.read_text(encoding="utf-8"))
                st.info("D2 chính thức đã loại một ảnh train có nhãn xung đột. Còn 201 ảnh từ nguồn v5, không thêm ảnh ngoài. Nhãn cộng đồng chưa xác nhận lâm sàng.")
                st.write("**Train / validation / test** · 140 / 31 / 30")
                st.download_button("Tải kiểm toán D2 gốc trước rà soát", data=external_audit_path.read_bytes(), file_name="kiem_toan_du_lieu_D2_goc.json", mime="application/json")
            st.download_button("Tải tóm tắt kiểm toán JSON", data=audit_path.read_bytes(),
                               file_name="vanname_v5_audit.json", mime="application/json")
            sheet = REPORT_ROOT / "vanname_v5_contact_sheet.jpg"
            if sheet.is_file():
                with st.expander("Xem bảng ảnh mẫu để rà nhãn"):
                    st.image(str(sheet), width="stretch")
                    st.caption("Ảnh mẫu lấy từ ZIP để kiểm toán bằng mắt; không tự động gán lại nhãn hay đưa vào huấn luyện.")
        else:
            st.info("Chưa có biên bản kiểm toán tôm thẻ trong bản dự án này.")

if knowledge_area.open and signs_tab.open:
    with signs_tab:
        st.subheader("Hình tham khảo và dấu hiệu nhìn thấy")
        st.info("Các hình từ bài báo nghiên cứu giúp đối chiếu dấu hiệu. Chúng không nằm trong tập huấn luyện và không thêm nhóm bệnh mới vào mô hình hiện tại.")
        reference_root = ROOT / "data" / "raw" / "public_research_figures_2026-11-14"
        reference_manifest = reference_root / "manifest.csv"
        if reference_manifest.is_file():
            references = pd.read_csv(reference_manifest)
            for index in range(0, len(references), 2):
                for column, entry in zip(st.columns(2, gap="large"), references.iloc[index:index + 2].to_dict("records")):
                    with column.container(border=True):
                        st.markdown(f"#### {entry['disease_context']}")
                        st.image(str(reference_root / entry["file"]), width="stretch")
                        st.write(f"**Loài trong nghiên cứu:** {entry['species']}")
                        st.write(f"**Dấu hiệu nhìn thấy:** {entry['visible_signs_vi']}")
                        st.caption(entry["limitation"])
                        st.markdown(f"[Bài báo và chú thích hình]({entry['article_url']}) · {entry['license']}")
        else:
            st.caption("Chưa có thư viện hình tham khảo trong bản dự án này.")

if knowledge_area.open and guide_tab.open:
    with guide_tab:
        st.subheader("Hướng dẫn sử dụng")
        st.markdown("1. Tải ảnh rõ nét tại **Phân tích ảnh → Chọn ảnh**.\n2. Ứng dụng tự nhận diện loài và hiển thị một kết quả cho từng ảnh.\n3. Nếu đã biết loài, bật **Chọn bộ dữ liệu thủ công**. Chọn D1 cho tôm sú, D2 cho tôm thẻ hoặc D3 để xem dấu hiệu đốm trắng.")
        st.markdown("#### Các chức năng mở rộng")
        st.write("**So sánh mô hình:** dùng một ảnh và một bộ nhãn để xem dự đoán, điểm nhãn và độ đúng test của từng mô hình. Sự đồng thuận giữa mô hình không xác nhận bệnh.")
        st.write("**Nhiều ảnh:** tải tối đa 12 ảnh ngay tại mục Phân tích ảnh và xem kết quả từng hình. Ảnh trùng nội dung được bỏ qua. Có thể lưu CSV trong thư mục reports/demo_exports trên ổ D.")
        st.write("**Nhật ký ao:** nhập số con quan sát và dấu hiệu nhìn thấy theo ngày; dữ liệu được lưu trong reports/pond_diary.csv trên ổ D. Nhật ký không được dùng để train hoặc kết luận nguyên nhân bệnh.")
        st.markdown("#### Hiểu kết quả")
        st.write("Phần trăm là điểm softmax giữa các lớp của một bộ, không phải xác suất bệnh được xác nhận. Grad-CAM chỉ minh họa vùng ảnh ảnh hưởng đến điểm của mô hình, không chỉ ra nguyên nhân sinh học.")
        for key in available_ids:
            with st.expander(DATASETS[key]["title"]):
                st.write(DATASETS[key]["about"])
                st.write("**Loài:** " + DATASETS[key]["species"])
                st.write("**Nhóm:** " + DATASETS[key]["classes"])
                st.markdown(f"[Xem nguồn dữ liệu]({registry[key].get('source_url', '')})")

if metrics_tab.open:
    with metrics_tab:
        st.subheader("3 bộ độc lập · 15 cấu hình chính thức")
        st.markdown("#### Phân tích tự động · bản đang dùng")
        checked = ROOT / "reports/kiem_tra_tu_dong_20261229.json"
        if checked.is_file():
            verified = json.loads(checked.read_text(encoding="utf8"))
            rows_auto = []
            for code, species_title in [("D1","Tôm sú"),("D2","Tôm thẻ")]:
                detected, known, joint, total = verified["counts"][code]
                rows_auto.append({"Loài":species_title,"Nhận đúng loài":f"{detected}/{total}","Đúng nhãn khi biết loài":f"{known}/{total} ({known/total:.2%})","Đúng cả hai":f"{joint}/{total} ({joint/total:.2%})"})
            st.dataframe(pd.DataFrame(rows_auto),hide_index=True,width="stretch")
        st.caption("Kiểm tra ngày 29/12/2026 · Nhận loài đợt 14, D1 đợt 04 và D2 đợt 12. D3 kiểm tra chú thích đốm trắng theo lựa chọn thủ công.")
        st.subheader("Kết quả trên tập kiểm thử · thí nghiệm gốc")

        st.caption("Chỉ số tính theo nhãn nguồn. Các tập test đã dùng lại trong quá trình phát triển.")
        with st.expander("Xem 15 cấu hình chính thức và nguồn dữ liệu"):
            from shrimp_ml.study_protocol import get_protocol
            historical = get_protocol()["configurations"]
            overview = []
            for i, dataset_key in enumerate(DEMO_DATASET_IDS, 1):
                for item in historical:
                    if item["dataset_id"] != dataset_key:
                        continue
                    overview.append({"Bộ": f"D{i}", "Mô hình": MODEL_NAMES.get(item["model_id"], item["model_id"]),
                                     "Đúng / tổng": f"{item['test_correct']}/{item['test_n']}",
                                     "Accuracy": f"{item['test_accuracy']:.2%}", "Macro-F1": f"{item['test_macro_f1']:.2%}"})
            st.dataframe(pd.DataFrame(overview), hide_index=True, width="stretch")
            st.caption("D2 đã rà soát dùng cùng 201 ảnh cho cả 5 mô hình. D2 mở rộng được lưu riêng.")
            for i, dataset_key in enumerate(DEMO_DATASET_IDS, 1):
                st.markdown(f"[{DATASETS[dataset_key]['title']}]({registry[dataset_key]['source_url']})")
        st.caption("Chọn bộ để xem kết quả của thí nghiệm gốc. Các bản cập nhật cho chế độ tự động được trình bày riêng." if revision == "refined" else "Bản trước tinh chỉnh")
        chosen_metrics = st.selectbox("Chọn bộ ảnh để xem đánh giá", available_ids, index=available_ids.index(scope), key="metrics_for_" + scope, format_func=lambda key: DATASETS[key]["title"])
        active_d2 = chosen_metrics == EXTERNAL_DATASET
        if active_d2:
            st.write("**D2 đã rà soát · 140 train · 31 validation · 30 test**")
        metrics = pd.DataFrame([dict(model_id=row["model_id"], test_accuracy=row["test_accuracy"],
            test_macro_f1=row["test_macro_f1"], test_samples=row["test_n"])
            for row in historical if row["dataset_id"] == chosen_metrics])
        if chosen_metrics == "shrimp_web_curated":
            probe = json.loads(model_report_path(chosen_metrics, PROBE_ID, revision).read_text(encoding="utf8"))["test"]
            st.metric("D3 · DINOv2 tăng cường", f"{probe['correct']}/{probe['n']} · {probe['accuracy']:.2%}")
        if not metrics.empty:
            metrics["model_id"] = metrics["model_id"].map(lambda name: MODEL_NAMES.get(name, name))
            metrics = metrics.rename(columns={"model_id": "Mô hình", "test_accuracy": "Accuracy", "test_macro_f1": "Macro-F1", "test_samples": "Số ảnh test"})
            comparison_frame = metrics[["Mô hình", "Accuracy", "Macro-F1", "Số ảnh test"]].style.format({"Accuracy": "{:.2%}", "Macro-F1": "{:.2%}"})
            if chosen_metrics == "shrimp_web_curated" and revision == "refined":
                with st.expander("So sánh 5 mô hình chính thức trên D3"):
                    st.dataframe(comparison_frame, hide_index=True, width="stretch")
            else:
                st.dataframe(comparison_frame, hide_index=True, width="stretch")
            st.caption("Kết quả của bộ test, không phải điểm của ảnh tải lên. Không so sánh trực tiếp giữa các bộ khác nguồn và nhãn.")
            if revision == "refined":
                st.caption("Kết quả test nội bộ được dùng lại để so sánh phiên bản. Cần tập kiểm định độc lập có nhãn xác nhận.")

        if active_d2:
            audit_file = ROOT / "reports/doi_chieu_d2_ngoai_nguon_233319.json"
            audit_digest = RELEASE["dataset_overrides"][EXTERNAL_DATASET].get("checkpoint_sha256")
            if audit_file.is_file():
                try:
                    external_audit = json.loads(audit_file.read_text(encoding="utf-8")).get(audit_digest)
                except (OSError, ValueError, AttributeError):
                    external_audit = None
                if external_audit:
                    st.subheader("D2 gốc · Đối chiếu ảnh ngoài tập huấn luyện")
                    st.warning(f"EfficientNet-B0 khớp nhãn nguồn trên {external_audit['matches']} ảnh. Cả 11 ảnh mang nhãn IMNV đều bị xếp sang nhóm khác.")
                    st.dataframe(pd.DataFrame(external_audit["per_label"]), hide_index=True, width="stretch")
                    st.caption("Trong 50 ảnh cũ, 48 ảnh có một nhãn và 2 ảnh đồng nhiễm được loại khỏi phép tính. Mẫu này chỉ gồm ảnh có nhãn bệnh, đã dùng để so sánh nhiều lần. Chưa có xét nghiệm đối chiếu từng con cho toàn bộ mẫu.")
        report_model = get_protocol()["dataset_defaults"][chosen_metrics]["model_id"]
        if chosen_metrics == "shrimp_web_curated" and revision == "refined":
            report_model = PROBE_ID
            st.info("D3 tăng cường · DINOv2: cấu hình đầu phân loại chọn bằng đánh giá chéo 5 phần theo nhóm trong tập train. Biến thể lật/sáng tối chỉ tạo từ ảnh train. Báo cáo test là kiểm thử nghiên cứu dùng lại; chưa xác nhận tác nhân bệnh bằng xét nghiệm.")
            readable_report = ROOT / "experiments/d3_tang_cuong_2026-11-25/KẾT QUẢ D3 VÀ KIỂM CHỨNG.html"
            if readable_report.is_file():
                st.download_button("Tải báo cáo D3 và kiểm chứng", readable_report.read_bytes(),
                                   file_name=readable_report.name, mime="text/html", key="download_d3_evidence")
        report_path = model_report_path(chosen_metrics, report_model, revision)
        if report_path.is_file():
            with report_path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            if report_model == PROBE_ID:
                report = {"class_names": report["class_names"], "confusion_matrix": report["test"]["confusion_matrix"]}
            names = [label_name(name) for name in report["class_names"]]
            matrix = pd.DataFrame(report["confusion_matrix"], index=names, columns=names)
            matrix.index.name = "Nhãn nguồn"
            matrix.columns.name = "Dự đoán"
            st.write("**Ma trận thí nghiệm gốc · " + MODEL_NAMES.get(report_model, report_model) + "**")
            st.dataframe(matrix, width="stretch")
            st.caption("Hàng là nhãn nguồn. Cột là dự đoán của mô hình.")

with pixel_tab:
    pixel_predictor = None
    pixel_prediction_key = None
    if ai_mode and image is not None and scans and uploads and len(uploads)==1 and scans[0]==identity:
        pixel_prediction_key = ("auto09",scans[2])
        def pixel_predictor():
            _,_,q,guess = scans[1][0]
            if q is None:
                q,guess=ai_scan(image)
            species_key = guess or auto_species(q)[0]
            answer,_=main_answer(q,species_key,image)
            answer["dataset_id"] = species_key
            answer["model_id"] = "efficientnet_b0" if species_key == EXTERNAL_DATASET else "ai_two_stage"
            answer["species_name"]=("Tôm sú" if species_key=="tiger_shrimp_bd" else "Tôm thẻ chân trắng") + (" (ước đoán)" if guess is None else "")
            answer["tentative"]=guess is None or answer["low_support"]
            return answer
    elif image is not None and selected_ids:
        pixel_dataset = selected_ids[0]
        if len(selected_ids) > 1:
            pixel_dataset = st.selectbox(
                "Nguồn đối chiếu cho phân tích điểm ảnh", selected_ids,
                format_func=ANALYSIS_SOURCE_NAMES.__getitem__,
            )
        pixel_model = run_models[pixel_dataset]
        pixel_path = model_file(pixel_dataset, pixel_model, revision)
        pixel_stat = pixel_path.stat()
        pixel_prediction_key = (revision, scope, pixel_dataset, pixel_model, pixel_stat.st_mtime_ns)

        def pixel_predictor():
            device = "cuda" if torch.cuda.is_available() else "cpu"
            with inference_lock():
                predictor = cached_predictor(str(pixel_path), pixel_stat.st_mtime_ns, pixel_stat.st_size, device)
                result = (explain_probe(image, predictor, torch.device(device)) if pixel_model == PROBE_ID
                          else predict_loaded(image, predictor, torch.device(device)))
            result.pop("overlay", None)
            result["dataset_id"] = pixel_dataset
            result["model_id"] = pixel_model
            result["species_name"] = DATASET_SPECIES.get(pixel_dataset, "Chưa xác định")
            result["test_accuracy"] = test_accuracy(pixel_dataset, pixel_model, revision)
            return result

    render_pixel_panel(image, predictor=pixel_predictor, prediction_key=pixel_prediction_key)
