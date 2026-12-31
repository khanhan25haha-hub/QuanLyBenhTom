"""Train four CNNs and one DINOv2 classifier independently per selected dataset.

Use --plan-only to inspect the commands without training. No automatic
deployment and no overwrite of the accepted demo weights.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.study_protocol import DEMO_DATASET_IDS, get_protocol
from shrimp_ml.release import get_release


def main():
    parser=argparse.ArgumentParser(description='Huấn luyện bốn CNN và DINOv2 riêng trên từng bộ dữ liệu')
    parser.add_argument('--active-three',action='store_true',help='Chỉ dùng ba bộ D1–D3 hiện hành')
    parser.add_argument('--run-id',default='chinh_thuc_15_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    if not args.run_id or Path(args.run_id).name!=args.run_id:parser.error('run-id phải là một tên thư mục')
    protocol=get_protocol();release=get_release(ROOT)
    cnn=[m for m in protocol['models'] if m!='dinov2_linear_probe']
    assert len(cnn)==4 and len(protocol['datasets'])==3 and 'dinov2_linear_probe' in protocol['models']
    datasets=list(DEMO_DATASET_IDS) if args.active_three else protocol['datasets']
    expected_cnn=len(cnn)*len(datasets)
    expected_total=expected_cnn+len(datasets)
    cnn_run=args.run_id+'_cnn';probe_run=args.run_id+'_dinov2'
    commands=[
        [sys.executable,'-B','-u','-m','shrimp_ml.train_refined','--run-id',cnn_run,
         '--datasets',*datasets,'--models',*cnn,'--fresh-datasets','whiteleg_external','--source-run-id',release['run_id'],
         '--input-policy','rgb_foreground_mask_v1','--epochs','10','--min-epochs','4','--patience','4',
         '--batch-size','4','--backbone-lr','0.00001','--head-lr','0.00005','--seed','20261130',
         '--context-crop-min','0.85','--sensitivity-focus','0.25'],
        [sys.executable,'-B','-u','scripts/train_sensitivity_probes.py','--run-id',probe_run,'--seed','20261130'],
    ]
    if args.active_three:
        commands[-1].extend(['--datasets', *datasets])
    hashes={}
    for ds in datasets:
        with (ROOT/protocol['manifests'][ds]).open('rb') as f:hashes[ds]=hashlib.file_digest(f,'sha256').hexdigest()
    for ds in datasets:
        if ds in protocol['original_data_manifest_sha256'] and hashes[ds]!=protocol['original_data_manifest_sha256'][ds]:raise ValueError('D1–D3 phải giữ riêng và giữ nguyên manifest gốc: '+ds)
    plan=dict(protocol='3x5',data_dirs=protocol['data_dirs'],datasets=datasets,models=protocol['models'],expected_cnn=expected_cnn,expected_dino_heads=len(datasets),
              expected_total=expected_total,commands=commands,manifest_sha256=hashes,auto_activate=False,
              phase='planned_only' if args.plan_only else 'training_requested',new_images_added_by_this_runner=0)
    out=ROOT/'experiments'/args.run_id;out.mkdir(exist_ok=True)
    plan_path=out/'plan.json'
    if plan_path.is_file():
        old=json.loads(plan_path.read_text(encoding='utf8'))
        for key in ['datasets','models','commands','manifest_sha256']:
            if old[key]!=plan[key]:raise ValueError('Không thay đổi kế hoạch của một lượt đã đăng ký: '+key)
    plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if args.plan_only:
        print('Chỉ lập kế hoạch; chưa huấn luyện và chưa đổi demo.',flush=True)
        return 0
    env=os.environ.copy();env['SHRIMP_PROTOCOL']='3x5';env['PYTHONUTF8']='1';env['PYTHONDONTWRITEBYTECODE']='1'
    for command in commands:subprocess.run(command,cwd=ROOT,env=env,check=True)
    statuses=[json.loads((ROOT/'experiments'/run/'completion.json').read_text(encoding='utf8')) for run in [cnn_run,probe_run]]
    assert all(not s['failures'] and s['completed']==s['expected'] for s in statuses)
    count=sum(s['completed'] for s in statuses);assert count==expected_total
    (out/'completion.json').write_text(json.dumps(dict(completed=count,expected=expected_total,failures=[],cnn_run=cnn_run,probe_run=probe_run,activated=False,
        note='Cần kiểm tra báo cáo và suy luận trước khi thay mô hình demo; không tự suy ra độ chính xác cao hơn.'),ensure_ascii=False,indent=2),encoding='utf8')
    print(f'Đã hoàn tất {expected_cnn} CNN + {len(datasets)} đầu DINOv2. Kết quả mới chưa được kích hoạt tự động.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
