"""Select four existing trained CNN families plus DINOv2; never rank by test.

This publishes an inventory of existing training artifacts, not a new training
run. Original datasets, checkpoints and historical experiments are retained.
"""
from pathlib import Path
import csv
import hashlib
import html
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.release import get_release,probe_run_root
from shrimp_ml.model_zoo import MODEL_IDS
from shrimp_ml.auto_selection import recommend_model

OUT=ROOT/'reports/he_thong_4_bo_20_mo_hinh_2026-11-30'
OUT.mkdir(exist_ok=True)
PROBE='dinov2_linear_probe'
NAMES={'shrimp_disease_image_bd':'D1 · ShrimpDiseaseImageBD',
       'tiger_shrimp_bd':'D2 · TigerShrimpBD — tôm sú',
       'shrimp_web_curated':'D3 · Ảnh có chú thích đốm trắng',
       'whiteleg_external':'D4 · Tổng hợp mở rộng bệnh tôm'}


def read(path):return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    release=get_release(ROOT)
    assert len(release['datasets'])==4 and len(set(release['datasets']))==4
    sources=[]
    for dataset in release['datasets']:
        for model in [*MODEL_IDS,PROBE]:
            directory=(probe_run_root(ROOT,dataset,release)/dataset if model==PROBE else ROOT/'experiments'/release['run_id']/dataset/model)
            path=directory/('report.json' if model==PROBE else 'test_report.json')
            report=read(path)
            assert report['model_id']==model and report['dataset_id']==dataset
            val=report.get('validation_macro_f1',report.get('validation',{}).get('macro_f1'))
            loss=report.get('validation_nll',report.get('validation',{}).get('log_loss'))
            if val is None:
                with (directory/'history.csv').open(encoding='utf-8-sig') as f:history=list(csv.DictReader(f))
                chosen=next(r for r in history if int(r['epoch'])==report['best_epoch'])
                val=float(chosen['val_macro_f1']);loss=float(chosen['val_loss'])
            test=report['test'] if model==PROBE else report
            checkpoint=directory/('linear_head.npz' if model==PROBE else 'best.pt')
            sources.append(dict(dataset_id=dataset,dataset_title=NAMES[dataset],model_id=model,
                validation_macro_f1=float(val),validation_nll=float(loss),
                test_accuracy=test['accuracy'],test_macro_f1=test['macro_f1'],
                test_n=int(test.get('n',test.get('test_samples',0))),
                test_correct=int(test.get('correct',test.get('correct_predictions',0))),
                class_names=report['class_names'],checkpoint=str(checkpoint.relative_to(ROOT)),
                checkpoint_sha256=sha(checkpoint),report=str(path.relative_to(ROOT)),report_sha256=sha(path),
                test_predictions=str((directory/'test_predictions.csv').relative_to(ROOT)),
                training_method='Đầu phân loại học từ đặc trưng DINOv2; backbone giữ cố định' if model==PROBE else 'CNN tinh chỉnh bằng ảnh train',
                clinical_validation=False,test_reused=True))
    scores={m:sum(r['validation_macro_f1'] for r in sources if r['model_id']==m)/4 for m in MODEL_IDS}
    removed=min(scores,key=lambda m:(scores[m],m))
    active=[m for m in MODEL_IDS if m!=removed]+[PROBE]
    assert len(active)==5
    selected=[r for r in sources if r['model_id'] in active]
    defaults={}
    for dataset in release['datasets']:
        candidates=[r for r in selected if r['dataset_id']==dataset]
        best=min(candidates,key=lambda r:(-r['validation_macro_f1'],r['validation_nll'],r['model_id']))
        override=release.get('dataset_overrides',{}).get(dataset,{})
        chosen=override.get('default_model',best['model_id'])
        assert chosen in active
        defaults[dataset]=dict(model_id=chosen,reason='Giữ D3 tăng cường đã duyệt; test nghiên cứu đã dùng lại' if chosen!=best['model_id'] else 'Macro-F1 validation cao nhất; hòa thì NLL thấp nhất',
                               validation_winner=best['model_id'],selection_uses_test=False if chosen==best['model_id'] else None)
    protocol=dict(version=1,published_on='2026-11-30',datasets=list(release['datasets']),dataset_titles=NAMES,
        models=active,expected_configurations=20,removed_cnn=removed,
        cnn_mean_validation_macro_f1=scores,removal_rule='Thay CNN có Macro-F1 validation trung bình thấp nhất trên bốn bộ; không dùng điểm test hoặc điểm ảnh tải lên để chọn CNN cần thay.',
        requested_dinov2_kept=True,dataset_defaults=defaults,release_run=release['run_id'],
        configurations=selected,original_data_manifest_sha256={d:sha(ROOT/'reports'/f'{d}_split_manifest.csv') for d in release['datasets']},
        development_dataset='whiteleg_external',new_training_performed_in_protocol_publication=False,
        d4_expansion_policy='Các nguồn bổ sung thuộc D4, không tạo D5. Ghi nguồn, quyền sử dụng, loài, kiểu ảnh, nhãn và nhóm chống trùng trước khi chia tập. Chỉ đưa bệnh đã học vào điểm dự đoán.',
        generalization_status='Chưa có bằng chứng đủ để gọi một bộ/mô hình là chính xác nhất cho mọi ảnh Internet. D3 có hai lớp dấu hiệu, không so trực tiếp accuracy với bộ bốn lớp bệnh.',
        d4_support='D4 hiện học nhãn khỏe/IMNV/TSV/WSSV của nguồn tôm thẻ; các bệnh khác đang ở vùng ứng viên, chưa huấn luyện thêm.',
        old_artifacts_retained=True,clinical_validation=False)
    (ROOT/'config/study_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'DANH SÁCH 20 CẤU HÌNH.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
    flat=[{k:v for k,v in r.items() if k!='class_names'} for r in selected]
    with (OUT/'KẾT QUẢ 20 CẤU HÌNH.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    e=html.escape
    body=''.join('<tr><td>'+e(r['dataset_title'])+'</td><td>'+e(r['model_id'])+'</td><td>'+format(r['validation_macro_f1'],'.2%')+'</td><td>'+format(r['test_accuracy'],'.2%')+'</td><td>'+str(r['test_correct'])+'/'+str(r['test_n'])+'</td><td>'+e(', '.join(r['class_names']))+'</td></tr>' for r in selected)
    report='<!doctype html><meta charset="utf-8"><title>4 bộ dữ liệu và 20 cấu hình</title><style>body{font:16px system-ui;color:#143742;margin:32px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bdd0d4;padding:10px;text-align:left}a{color:#057c7a}</style><h1>4 bộ dữ liệu × 5 mô hình = 20 cấu hình chính thức</h1><p>Ngày 30/11/2026. Giữ D1–D3 riêng; D4 là bộ tổng hợp mở rộng. Thay '+e(removed)+' bằng DINOv2 theo validation. DINOv2 học đầu phân loại, backbone giữ cố định.</p><p>Đây là danh sách các trọng số đã huấn luyện và báo cáo thật đang được chọn; không phải một đợt train mới. Các bản lịch sử được lưu để đối chiếu, không tính thêm vào 20 cấu hình chính thức.</p><p>'+e(protocol['generalization_status'])+'</p><p>'+e(protocol['d4_support'])+'</p><table><tr><th>Bộ</th><th>Mô hình</th><th>Macro-F1 validation</th><th>Accuracy test</th><th>Đúng / tổng test</th><th>Nhãn nguồn</th></tr>'+body+'</table><p>Các tập test nghiên cứu đã được xem lại trong quá trình phát triển; chưa phải kiểm định lâm sàng hoặc kiểm thử độc lập ngoài nguồn. Không dùng accuracy giữa các bộ khác nhãn để chọn bộ mạnh nhất.</p>'
    (OUT/'BÁO CÁO 4 BỘ VÀ 20 MÔ HÌNH.html').write_text(report,encoding='utf8')
    print(json.dumps(dict(removed=removed,models=active,configurations=len(selected),defaults=defaults,cnn_validation_means=scores),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
