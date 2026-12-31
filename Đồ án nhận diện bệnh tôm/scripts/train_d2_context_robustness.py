"""Train-only context-crop robustness experiment for D2; reported image is held out."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
import torch
from torchvision import transforms
import shrimp_ml.train_refined as training
RUN='d2_giam_nham_dau_vang_2026-11-29'
original_load=training.load_data

def load_context_data(*args,**kwargs):
    bundle=original_load(*args,**kwargs)
    loaders,sets,*rest=bundle
    transform=sets['train'].transform
    # Transform RGBA together so foreground and RGB remain spatially aligned.
    transform.spatial=transforms.Compose([transforms.RandomResizedCrop((224,224),scale=(.55,1.),ratio=(.8,1.25)),transforms.RandomHorizontalFlip(),transforms.RandomAffine(degrees=8,translate=(.025,.025),scale=(.97,1.03))])
    return bundle

if __name__=='__main__':
    torch.set_num_threads(4)
    out=ROOT/'experiments'/RUN;out.mkdir(exist_ok=True)
    case=ROOT/'reports/kiem_tra_dau_vang_2026-11-29/anh_nguoi_dung.png'
    evidence={'run_id':RUN,'change':'train-only aligned RGBA RandomResizedCrop scale .55-1; original fixed val/test preprocessing','user_image_sha256':hashlib.sha256(case.read_bytes()).hexdigest(),'user_image_used_for_training':False,'user_image_used_for_selection':False,'clinical_label_confirmation':False,'selection':'validation macro-F1 then validation loss; test reused research benchmark, not external validation','source_run':'huan_luyen_diem_anh_2026-11-25','active_demo_release_changed':False}
    (out/'context_crop_protocol.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf8')
    training.load_data=load_context_data
    sys.argv=['train_refined','--run-id',RUN,'--datasets','tiger_shrimp_bd','--models','vgg16_bn','--input-policy','rgb_foreground_mask_v1','--source-run-id','huan_luyen_diem_anh_2026-11-25','--epochs','6','--min-epochs','3','--patience','3','--batch-size','8','--backbone-lr','0.00001','--head-lr','0.00005','--seed','20261129']
    training.main()