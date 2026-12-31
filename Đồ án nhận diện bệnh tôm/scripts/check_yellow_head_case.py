"""Reproduce a user-reported Yellow Head/Black Gill confusion without training."""
from pathlib import Path,PureWindowsPath
import sys,json,hashlib,gc,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
import torch,pandas as pd,imagehash
from PIL import Image
from shrimp_ml.demo_features import read_image
from shrimp_ml.inference import load_checkpoint,predict_loaded,explain_loaded
from shrimp_ml.model_zoo import MODEL_IDS
report=ROOT/'reports/kiem_tra_dau_vang_2026-11-29';report.mkdir(exist_ok=True)
source=Path(sys.argv[1])
raw=source.read_bytes();shutil.copy2(source,report/'anh_nguoi_dung.png');image=read_image(raw)
torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
release=json.loads((ROOT/'config/demo_release.json').read_text(encoding='utf8'));run=ROOT/'experiments'/release['run_id']
rows=[]
for model_id in MODEL_IDS:
 path=run/'tiger_shrimp_bd'/model_id/'best.pt'
 predictor=load_checkpoint(path,device);result=predict_loaded(image,predictor,device)
 details=json.loads((path.parent/'test_report.json').read_text(encoding='utf8'))
 matrix=details['confusion_matrix'];classes=details['class_names'];idx=classes.index('Yellow Head');recall=matrix[idx][idx]/sum(matrix[idx])
 row=dict(model_id=model_id,prediction=result['prediction'],confidence=result['confidence'],probabilities=result['probabilities'],checkpoint_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),test_accuracy=details['accuracy'],yellow_head_recall=recall,yellow_head_test_row=matrix[idx],class_order=classes)
 if model_id=='vgg16_bn':
  explained=explain_loaded(image,predictor,device);row['predict_and_explain_agree']=explained['prediction']==result['prediction'] and abs(explained['confidence']-result['confidence'])<1e-5
  explained['overlay'].save(report/'vung_anh_huong_vgg.png')
  row['cropped_border_diagnostic']=predict_loaded(image.crop((6,6,image.width-6,image.height-6)),predictor,device)
 rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 del predictor;gc.collect();torch.cuda.empty_cache()
manifest=pd.read_csv(ROOT/'reports/tiger_shrimp_bd_split_manifest.csv',keep_default_na=False)
ph=int(str(imagehash.phash(image)),16);nearest=[]
for r in manifest.itertuples():
 if r.status!='included':continue
 try:distance=(ph^int(str(r.phash),16)).bit_count()
 except ValueError:continue
 nearest.append(dict(distance=distance,label=r.class_name,split=r.split,group=r.group_id,path=str(ROOT/'data/processed/tiger_shrimp_bd'/Path(*PureWindowsPath(r.output_path).parts[-3:]))))
nearest=sorted(nearest,key=lambda x:x['distance'])[:12]
for n,r in enumerate(nearest[:4],1):shutil.copy2(r['path'],report/f"anh_gan_{n}_{r['label'].replace(' ','_')}.jpg")
result=dict(image_sha256=hashlib.sha256(raw).hexdigest(),image_dimensions=image.size,user_reported_label='Yellow Head',clinical_confirmation_available=False,models=rows,nearest_dataset_images=nearest,used_for_training=False,automatic_model_selection_changed=False)
(report/'ket_qua_kiem_tra.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print('Nearest:',json.dumps(nearest[:4],ensure_ascii=False),flush=True)
