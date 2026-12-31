"""Real inference for 20 official configurations, plus source-caption challenges.

Never trains on challenge images, selects a model using their outcomes, or calls
the small, previously inspected reference library an independent benchmark.
"""
from pathlib import Path,PureWindowsPath
import csv
import gc
import hashlib
import html
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.study_protocol import get_protocol
from shrimp_ml.inference import load_checkpoint,predict_loaded
from shrimp_ml.dino_probe import PROBE_ID,load_probe,predict_probe
from PIL import Image
import imagehash
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score

OUT=ROOT/'reports/he_thong_4_bo_20_mo_hinh_2026-11-30'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    protocol=get_protocol()
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifests={d:pd.read_csv(ROOT/'reports'/f'{d}_split_manifest.csv',keep_default_na=False) for d in protocol['datasets']}
    assert all(sha(ROOT/'reports'/f'{d}_split_manifest.csv')==protocol['original_data_manifest_sha256'][d] for d in protocol['datasets'])
    original=json.loads((ROOT/'data/raw/reference_library_2026-11-26/annotations.json').read_text(encoding='utf8'))
    photos=[]
    for photo in original:
        if photo['code'] not in {'WSSV','IMNV','TSV','YHV1'}:continue
        if any(p['file']==photo['file'] and p['species']==photo['species'] for p in photos):continue
        copy=dict(photo)
        copy['mixed_disease_and_control']=photo['code']=='YHV1'
        with Image.open(ROOT/photo['file']) as im:
            x,y,w,h=photo['crop'];crop=im.convert('RGB').crop((x,y,x+w,y+h));ph=int(str(imagehash.phash(crop)),16)
        matches=[]
        for ds,manifest in manifests.items():
            for split in ['train','val','test']:
                rows=manifest[(manifest['split']==split)&manifest['status'].eq('included')]
                hashes=[int(str(v),16) for v in rows.phash if str(v)]
                nearest=min(((ph^p).bit_count() for p in hashes),default=None)
                if nearest is not None and nearest<=6:matches.append(dict(dataset=ds,split=split,minimum_phash_distance=nearest))
        copy['similar_to_existing_data']=matches
        photos.append(copy)
    checked=[]
    challenges=[]
    train_examples=[]
    for entry in protocol['configurations']:
        ds,model=entry['dataset_id'],entry['model_id']
        path=ROOT/entry['checkpoint']
        assert sha(path)==entry['checkpoint_sha256'] and sha(ROOT/entry['report'])==entry['report_sha256']
        table=pd.read_csv(ROOT/entry['test_predictions'])
        expected_labels=entry['class_names']
        acc=accuracy_score(table.true_label,table.predicted_label)
        macro=f1_score(table.true_label,table.predicted_label,labels=expected_labels,average='macro',zero_division=0)
        assert len(table)==entry['test_n'] and abs(acc-entry['test_accuracy'])<1e-9 and abs(macro-entry['test_macro_f1'])<1e-8
        predictor=load_probe(path,device) if model==PROBE_ID else load_checkpoint(path,device)
        predict=predict_probe if model==PROBE_ID else predict_loaded
        samples=[]
        for label in expected_labels:
            row=table[table.true_label.eq(label)].iloc[0]
            image_path=ROOT/'data/processed'/ds/Path(*PureWindowsPath(row.path).parts[-3:])
            start=time.perf_counter()
            with Image.open(image_path) as image:result=predict(image.convert('RGB'),predictor,device)
            scores=dict(result['probabilities'])
            delta=max(abs(scores[name]-float(row['probability_'+name])) for name in expected_labels)
            assert result['model_id']==model and result['dataset_id']==ds and result['prediction']==row.predicted_label and delta<.002
            assert abs(sum(scores.values())-1)<1e-5
            samples.append(dict(true_label=label,prediction=result['prediction'],max_probability_difference=delta,seconds=time.perf_counter()-start))
            train_path=next(iter(sorted((ROOT/'data/processed'/ds/'train'/label).glob('*'))))
            with Image.open(train_path) as image:training=predict(image.convert('RGB'),predictor,device)
            train_examples.append(dict(dataset=ds,model=model,file=str(train_path.relative_to(ROOT)),source_label=label,prediction=training['prediction'],matches_source=training['prediction']==label))
        species='tiger' if ds=='tiger_shrimp_bd' else 'whiteleg' if ds=='whiteleg_external' else None
        mapping={'WSSV':'WSSV','YHV1':'Yellow Head'} if species=='tiger' else {'WSSV':'D4_WSSV','IMNV':'D4_IMNV','TSV':'D4_TSV'}
        for photo in photos:
            if species and photo['species']!=species:continue
            with Image.open(ROOT/photo['file']) as im:
                x,y,w,h=photo['crop'];image=im.convert('RGB').crop((x,y,x+w,y+h));result=predict(image,predictor,device)
            target=mapping.get(photo['code']) if species else None
            eligible=bool(target in expected_labels and not photo['mixed_disease_and_control'] and not photo['similar_to_existing_data'])
            reason=('Ảnh ghép nhóm bệnh và đối chứng' if photo['mixed_disease_and_control'] else
                    'Phát hiện gần trùng dữ liệu hiện có theo pHash' if photo['similar_to_existing_data'] else
                    'Không có nhãn/loài tương đương để chấm' if target not in expected_labels else
                    'Khớp nhãn chú thích nguồn; thư viện nhỏ đã được xem trong phát triển, không phải kiểm định độc lập')
            challenges.append(dict(dataset=ds,model=model,source_file=photo['file'],source_url=photo['url'],crop=photo['crop'],
                expected_label=target,prediction=result['prediction'],confidence=result['confidence'],
                eligible_source_caption_comparison=eligible,matches_source_caption=(result['prediction']==target) if eligible else None,
                similar_to_existing_data=photo['similar_to_existing_data'],reason=reason,used_for_training=False,clinical_validation=False))
        checked.append(dict(dataset=ds,model=model,test_rows_checked=len(table),recomputed_test_accuracy=acc,
            recomputed_test_macro_f1=macro,real_test_inference_by_class=samples,checkpoint_sha256=entry['checkpoint_sha256']))
        (OUT/'TIẾN ĐỘ KIỂM THỬ 20 CẤU HÌNH.json').write_text(json.dumps(dict(completed=len(checked),expected=20,last_dataset=ds,last_model=model),ensure_ascii=False,indent=2),encoding='utf8')
        print('VERIFIED',len(checked),'/20',ds,model,flush=True)
        del predictor
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    result=dict(passed=True,verified_configurations=len(checked),device=str(device),configurations=checked,
                training_image_examples=train_examples,source_caption_challenges=challenges,
                source_caption_test_is_independent=False,models_retrained_in_this_verification=False,
                policy='Đánh giá lại các mô hình đã train. Không đổi nhãn, điểm hoặc trọng số theo ảnh thử. Ví dụ train không phải độ chính xác toàn tập train. Test nghiên cứu đã dùng lại. Chưa có kiểm định lâm sàng.')
    (OUT/'KIỂM CHỨNG 20 CẤU HÌNH.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    defaults=[]
    for ds,value in protocol['dataset_defaults'].items():
        m=value['model_id'];eligible=[r for r in challenges if r['dataset']==ds and r['model']==m and r['eligible_source_caption_comparison']]
        defaults.append(dict(dataset=ds,model=m,eligible_reference_images=len(eligible),matches_source_caption=sum(r['matches_source_caption'] for r in eligible),independent_external_accuracy=None))
    (OUT/'ĐỐI CHIẾU ẢNH INTERNET.json').write_text(json.dumps(dict(defaults=defaults,challenges=challenges,independent_validation=False),ensure_ascii=False,indent=2),encoding='utf8')
    e=html.escape
    body=''.join('<tr><td>'+e(protocol['dataset_titles'][r['dataset']])+'</td><td>'+e(r['model'])+'</td><td>'+format(r['recomputed_test_accuracy'],'.2%')+'</td><td>'+str(len(r['real_test_inference_by_class']))+'</td></tr>' for r in checked)
    examples=''.join('<tr><td>'+e(r['dataset'])+'</td><td>'+e(r['model'])+'</td><td><a href="'+e(r['source_url'],quote=True)+'">'+e(Path(r['source_file']).name)+'</a></td><td>'+e(str(r['expected_label'] or 'Không chấm'))+'</td><td>'+e(r['prediction'])+'</td><td>'+('Khớp' if r['matches_source_caption'] else 'Không khớp' if r['matches_source_caption'] is not None else 'Không chấm')+'</td><td>'+e(r['reason'])+'</td></tr>' for r in challenges)
    doc='<!doctype html><meta charset="utf-8"><title>Kiểm thử 20 mô hình</title><style>body{font:16px system-ui;color:#163540;margin:30px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bfced2;padding:9px;vertical-align:top}a{color:#087b79}</style><h1>Kiểm thử thật 20 cấu hình · 30/11/2026</h1><p>'+e(result['policy'])+'</p><table><tr><th>Bộ</th><th>Mô hình</th><th>Accuracy từ CSV test</th><th>Số lớp chạy lại ảnh test</th></tr>'+body+'</table><h2>Thử ảnh Internet có chú thích nguồn</h2><p>Ghi cả kết quả sai. Loại ảnh gần trùng, khác hệ nhãn/loài và ảnh ghép bệnh-đối chứng khỏi phép so nhãn. Đây là thử thách tham khảo đã được xem trong phát triển, không đại diện độ chính xác trên Internet.</p><table><tr><th>Bộ</th><th>Mô hình</th><th>Ảnh / nguồn</th><th>Nhãn nguồn</th><th>Dự đoán thật</th><th>So nhãn</th><th>Phạm vi</th></tr>'+examples+'</table>'
    (OUT/'KẾT QUẢ KIỂM THỬ VÀ ẢNH INTERNET.html').write_text(doc,encoding='utf8')
    print(json.dumps(dict(passed=True,verified=len(checked),default_source_caption_checks=defaults),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
