"""Assemble a local release from individually verified non-regressing candidates."""
from pathlib import Path
from datetime import datetime
import sys
import json
import shutil
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import pandas as pd
from shrimp_ml.release import get_release, probe_run_root
from shrimp_ml.model_zoo import MODEL_IDS

RUN = ROOT / 'experiments/do_nhay_2026-11-29'
PROBES = ROOT / 'experiments/dinov2_do_nhay_2026-11-29'
DEST = ROOT / 'experiments/phat_hanh_da_kiem_chung_2026-11-29'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    evidence = read(RUN / 'KIỂM CHỨNG ĐỘ NHẠY.json')
    source = evidence['source_demo_release']
    assert get_release(ROOT) == source, 'Active release changed since experiment started; review needed'
    rows = evidence['rows']
    assert len(rows) == 24 and len(evidence['real_inference']) == 24
    accepted = [r for r in rows if r['eligible_for_reviewed_release']]
    decision = {'reviewed_at': datetime.now().isoformat(), 'accepted_candidates': [{'dataset': r['dataset'], 'model': r['model']} for r in accepted],
                'source_release': source, 'activation': False, 'clinical_validation': False,
                'policy': 'Retain source per model unless validation improves without sensitivity/specificity loss, and reused research test has no measured regression; not independent external validation'}
    if not accepted:
        decision['reason'] = 'No trained candidate passes all measured non-regression gates'
        write(RUN / 'QUYẾT ĐỊNH CẬP NHẬT.json', decision)
        print('No activation: all source models retained', flush=True)
        return
    if DEST.exists():
        raise ValueError('Refusing to overwrite an existing reviewed release directory')
    DEST.mkdir()
    write(DEST / 'source_release.json', source)
    records, proof = [], []
    overrides = dict(source.get('dataset_overrides', {}))
    for dataset in source['datasets']:
        for model in MODEL_IDS:
            row = next(r for r in rows if r['dataset'] == dataset and r['model'] == model)
            chosen = RUN if row['eligible_for_reviewed_release'] else ROOT / 'experiments' / source['run_id']
            source_dir = chosen / dataset / model
            target = DEST / dataset / model
            target.mkdir(parents=True)
            for name in ['best.pt', 'test_report.json', 'test_predictions.csv', 'history.csv', 'validation_predictions.csv']:
                path = source_dir / name
                if path.is_file():
                    shutil.copy2(path, target / name)
                    assert sha(path) == sha(target / name)
            report = read(target / 'test_report.json')
            records.append({'dataset_id': dataset, 'model_id': model, 'test_accuracy': report['accuracy'], 'test_macro_f1': report['macro_f1'],
                            'best_epoch': report['best_epoch'], 'actual_epochs': report['actual_epochs'], 'test_samples': report['test_samples'],
                            'correct_predictions': report['correct_predictions'], 'temperature': report['temperature'], 'training_seconds': report['training_seconds']})
            proof.append({'dataset': dataset, 'model': model, 'selected_from_run': chosen.name, 'checkpoint_sha256': sha(target / 'best.pt'), 'candidate_accepted': row['eligible_for_reviewed_release']})
        probe_row = next(r for r in rows if r['dataset'] == dataset and r['model'] == 'dinov2_linear_probe')
        if probe_row['eligible_for_reviewed_release']:
            previous = dict(overrides.get(dataset, {}))
            previous.update({'probe_run_id': PROBES.name, 'head_sha256': sha(PROBES / dataset / 'linear_head.npz'),
                             'reason_vi': 'Đầu phân loại DINOv2 được học lại bằng CV theo nhóm trong train; đã đối chiếu validation và test nghiên cứu dùng lại. Chưa kiểm định ngoài nguồn hoặc xác nhận bằng xét nghiệm.',
                             'test_reused': True, 'clinical_validation': False})
            overrides[dataset] = previous
        head_dir = (PROBES if probe_row['eligible_for_reviewed_release'] else probe_run_root(ROOT, dataset, source)) / dataset
        proof.append({'dataset': dataset, 'model': 'dinov2_linear_probe', 'selected_head_directory': str(head_dir.relative_to(ROOT)), 'head_sha256': sha(head_dir / 'linear_head.npz'), 'candidate_accepted': probe_row['eligible_for_reviewed_release']})
    pd.DataFrame(records).to_csv(DEST / 'model_comparison.csv', index=False, encoding='utf-8-sig')
    write(DEST / 'completion.json', {'completed': 20, 'expected': 20, 'failures': [], 'finished_at': datetime.now().isoformat(), 'type': 'Reviewed assembly of existing and retrained models; not 20 newly improved weights'})
    write(DEST / 'KIỂM CHỨNG PHÁT HÀNH.json', {'artifacts': proof, 'sensitivity_evidence_sha256': sha(RUN / 'KIỂM CHỨNG ĐỘ NHẠY.json'), 'source_cnn_training': RUN.name, 'source_probe_training': PROBES.name, 'clinical_validation': False, 'test_reused': True})
    release = dict(source)
    release.update({'run_id': DEST.name, 'name': 'Mô hình đã kiểm chứng · 29/11/2026', 'dataset_overrides': overrides,
                    'verification_file': str((DEST / 'KIỂM CHỨNG PHÁT HÀNH.json').relative_to(ROOT)),
                    'selection': 'Per-model reviewed candidate/source assembly; defaults chosen by validation macro-F1 then NLL. Reused-test regression review; not independent validation.'})
    write(DEST / 'proposed_release.json', release)
    # Every candidate was already loaded and checked against its own CSV;
    # copied artifacts are byte-identical. Activate only the complete assembly.
    write(ROOT / 'config/demo_release.json', release)
    assert get_release(ROOT)['run_id'] == DEST.name
    decision.update({'activation': True, 'new_release': release, 'artifact_selection': proof})
    write(RUN / 'QUYẾT ĐỊNH CẬP NHẬT.json', decision)
    print('Activated reviewed local release:', len(accepted), 'improved candidates; others retained from source', flush=True)


if __name__ == '__main__':
    main()
