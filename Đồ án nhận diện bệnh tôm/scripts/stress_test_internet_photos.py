"""Internet-photo stress test of all active CNN/probe checkpoints; no training."""
from pathlib import Path,PureWindowsPath
import sys,json,csv,hashlib,gc,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
import requests,imagehash,pandas as pd,torch
from PIL import Image
from shrimp_ml.release import get_release,probe_run_root
from shrimp_ml.inference import load_checkpoint,predict_loaded
from shrimp_ml.dino_probe import load_probe,explain_probe
from shrimp_ml.model_zoo import MODEL_IDS
OUT=ROOT/'reports/thu_anh_internet_2026-11-29';OUT.mkdir(exist_ok=True)
sources=[dict(id='yhv_cfia',file='yhv_cfia.jpg',url='https://inspection.canada.ca/sites/default/files/legacy/DAM/DAM-animals-animaux/STAGING/images-images/aqua_dis_yellowhead_factsheet_image_1328769441831_eng.jpg',source='https://inspection.canada.ca/en/animal-health/aquatic-animals/diseases/reportable-diseases/yellow-head-disease/fact-sheet',expected='Yellow Head',species='tiger',mixed=True),dict(id='tsv_naca',file='tsv_naca.jpg',url='https://library.enaca.org/Health/FieldGuide/images/tau2.jpg',source='https://library.enaca.org/Health/FieldGuide/html/cv025tau.htm',expected='D4_TSV',species='whiteleg',mixed=False),dict(id='imnv_naca',file='imnv_naca.jpg',url='https://library.enaca.org/Health/FieldGuide/images/IMNb.jpg',source='https://library.enaca.org/Health/FieldGuide/html/cv045im.htm',expected='D4_IMNV',species='whiteleg',mixed=False)]
for s in sources:
 r=requests.get(s['url'],timeout=25);r.raise_for_status();(OUT/s['file']).write_bytes(r.content)
 with Image.open(OUT/s['file']) as im:im.verify()
 s['sha256']=hashlib.sha256(r.content).hexdigest();s['rights']='AGDAFF-NACA 2007 / D.V. Lightner, noncommercial credited reference; CFIA attribution retained';s['use_for_training']=False
sources.append(dict(id='user_reported_yellow_head',file=str(ROOT/'reports/kiem_tra_dau_vang_2026-11-29/anh_nguoi_dung.png'),expected='Yellow Head',species='tiger',mixed=False,clinical_confirmation=False,use_for_training=False))
(OUT/'sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf8')
torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');release=get_release(ROOT);rows=[];audits=[]
for dataset in release['datasets']:
 manifest=pd.read_csv(ROOT/'reports'/f'{dataset}_split_manifest.csv',keep_default_na=False);train=manifest[(manifest['split']=='train') & (manifest.status=='included')]
 for s in sources:
  with Image.open(OUT/s['file']) as im:ph=int(str(imagehash.phash(im.convert('RGB'))),16)
  distances=[(ph^int(str(p),16)).bit_count() for p in train.phash if str(p)]
  near=min(distances) if distances else None;audits.append(dict(dataset=dataset,image=s['id'],minimum_train_phash_distance=near,near_training_image=near is not None and near<=6))
 for model in [*MODEL_IDS,'dinov2_linear_probe']:
  path=(probe_run_root(ROOT,dataset,release)/dataset/'linear_head.npz' if model=='dinov2_linear_probe' else ROOT/'experiments'/release['run_id']/dataset/model/'best.pt')
  predictor=load_probe(path,device) if model=='dinov2_linear_probe' else load_checkpoint(path,device)
  for s in sources:
   with Image.open(OUT/s['file']) as im:image=im.convert('RGB')
   start=time.perf_counter();r=explain_probe(image,predictor,device) if model=='dinov2_linear_probe' else predict_loaded(image,predictor,device);names={n for n,_ in r['probabilities']};supported=s['expected'] in names
   audit=next(a for a in audits if a['dataset']==dataset and a['image']==s['id'])
   rows.append(dict(dataset=dataset,model=model,image=s['id'],source_label=s['expected'],prediction=r['prediction'],confidence=r['confidence'],expected_label_supported=supported,matches_source_label=(r['prediction']==s['expected']) if supported else None,mixed_disease_and_control=s.get('mixed',False),near_training_image=audit['near_training_image'],clinical_confirmation=s.get('clinical_confirmation','source caption only'),probabilities=r['probabilities'],seconds=round(time.perf_counter()-start,3)))
  (OUT/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8');print('DONE',dataset,model,flush=True)
  del predictor;gc.collect();torch.cuda.empty_cache()
(OUT/'overlap_audit.json').write_text(json.dumps(audits,indent=2),encoding='utf8')
with (OUT/'TẤT CẢ MÔ HÌNH VÀ ẢNH THỬ.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k!='probabilities']);w.writeheader();w.writerows({k:v for k,v in r.items() if k!='probabilities'} for r in rows)
print('COMPLETE',len(rows),'predictions; mixed/seen/unsupported cases never called independent clinical accuracy',flush=True)