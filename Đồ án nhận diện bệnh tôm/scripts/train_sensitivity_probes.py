"""Retrain four DINOv2 heads; grouped train-CV, intact val/test, no forced labels."""
from pathlib import Path, PureWindowsPath
import argparse
from collections import Counter
from datetime import datetime
import sys
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scripts.train_dinov2_probe import ImagePaths, features, evaluate
from scripts.train_d3_augmented_probe import TrainingViews, group_weights
from shrimp_ml.sensitivity import negative_index, sensitivity_metrics
from shrimp_ml.release import get_release, probe_run_root

RUN = ROOT / 'experiments/dinov2_do_nhay_2026-11-29'
SEED = 20261129


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def probabilities_from_saved(path, x):
    with np.load(path, allow_pickle=False) as a:
        scores = ((x - a['scaler_mean']) / a['scaler_scale']) @ a['coef'].T + a['intercept']
    if scores.shape[1] == 1:
        scores = np.concatenate([np.zeros_like(scores), scores], axis=1)
    scores -= scores.max(axis=1, keepdims=True)
    values = np.exp(scores)
    return values / values.sum(axis=1, keepdims=True)


def main():
    global RUN, SEED
    parser=argparse.ArgumentParser(description='Huấn luyện bốn đầu DINOv2 bằng CV theo nhóm trong train')
    parser.add_argument('--run-id',default=RUN.name)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--datasets',nargs='+',choices=get_release(ROOT)['datasets'])
    args=parser.parse_args()
    if not args.run_id or Path(args.run_id).name!=args.run_id:
        parser.error('run-id phải là một tên thư mục')
    RUN=ROOT/'experiments'/args.run_id
    SEED=args.seed
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    release = get_release(ROOT)
    datasets=args.datasets or release['datasets']
    if len(datasets)!=len(set(datasets)):
        parser.error('Mỗi bộ dữ liệu chỉ được chọn một lần')
    cache = ROOT / 'work/torch_cache/hub'
    backbone_path = cache / 'checkpoints/dinov2_vits14_pretrain.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = torch.hub.load(str(cache / 'facebookresearch_dinov2_main'), 'dinov2_vits14', source='local', pretrained=False)
    backbone.load_state_dict(torch.load(backbone_path, map_location='cpu', weights_only=True))
    backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    plan = {
        'seed': SEED, 'datasets': datasets, 'new_source_images': 0,
        'backbone': ('Frozen DINOv2 ViT-S/14; only four logistic heads retrained' if args.datasets is None
                     else 'Frozen DINOv2 ViT-S/14; one logistic head per dataset'),
        'selection': 'grouped cross-validation on TRAIN only: macro-F1 then log-loss',
        'grid': {'C': [.01, .1, 1., 10.], 'positive_class_cost': [1., 1.5], 'group_class_balanced': [False, True]},
        'training_weights': 'Class/group balanced within fit folds, multiplied by candidate positive cost',
        'augmentation': 'D3: original, mirror, brightness .90/1.10; other sets: original',
        'test_policy': 'Unchanged reused research test; not independent external/clinical validation',
        'negative_labels_retained': True, 'source_demo_release': release,
        'backbone_sha256': hashlib.sha256(backbone_path.read_bytes()).hexdigest(),
    }
    plan_path = RUN / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf8')) != plan:
        raise ValueError('Refusing to change registered probe plan')
    write(plan_path, plan)
    summary = []
    for dataset in plan['datasets']:
        output = RUN / dataset
        output.mkdir(exist_ok=True)
        if (output / 'report.json').is_file():
            summary.append(json.loads((output / 'report.json').read_text(encoding='utf8')))
            print('RESUME', dataset, flush=True)
            continue
        from shrimp_ml.study_protocol import training_paths
        folder, manifest_path = training_paths(dataset)
        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        manifest = manifest[manifest.status.eq('included')]
        assert manifest.groupby('group_id').split.nunique().max() == 1
        assert manifest.groupby('sha256').split.nunique().max() == 1
        lookup = {tuple(PureWindowsPath(r.output_path).parts[-3:]): r.group_id for r in manifest.itertuples()}

        classes = sorted(p.name for p in (folder / 'train').iterdir() if p.is_dir())
        negative = negative_index(classes)
        arrays = {}
        original_n = 0
        for split in ['train', 'val', 'test']:
            ds = ImagePaths(folder / split, classes)
            if split == 'train':
                original_n = len(ds)
                if dataset == 'shrimp_web_curated':
                    ds = TrainingViews(ds)
            print('FEATURES', dataset, split, len(ds), flush=True)
            arrays[split] = features(backbone, ds, device)
        x, y, paths = arrays['train']
        groups = np.asarray([lookup[tuple(PureWindowsPath(p).parts[-3:])] for p in paths])
        per_class_groups = Counter(label for label, group in set(zip(y.tolist(), groups.tolist())))
        n_folds = min(5, min(per_class_groups.values()))
        if n_folds < 2:
            raise ValueError('Insufficient independent train groups for CV')
        folds = list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=SEED).split(x, y, groups))
        write(output / 'folds.json', [{'fold': i, 'fit_groups': sorted(set(groups[a])), 'held_out_groups': sorted(set(groups[b]))} for i, (a, b) in enumerate(folds)])
        candidates, best = [], None
        for balanced in [False, True]:
          for cost in [1., 1.5]:
            for c in [.01, .1, 1., 10.]:
                probs = np.zeros((len(y), len(classes)))
                for fit, held in folds:
                    assert not set(groups[fit]) & set(groups[held])
                    assert set(y[fit]) == set(range(len(classes)))
                    scaler = StandardScaler().fit(x[fit])
                    weights = (group_weights(y[fit], groups[fit]) if balanced else np.ones(len(fit))) * np.where(y[fit] == negative, 1., cost)
                    head = LogisticRegression(C=c, max_iter=3000, random_state=SEED)
                    head.fit(scaler.transform(x[fit]), y[fit], sample_weight=weights)
                    probs[held] = head.predict_proba(scaler.transform(x[held]))
                scores = evaluate(y, probs, classes)
                entry = {'C': c, 'positive_class_cost': cost, 'group_class_balanced': balanced, **scores}
                candidates.append(entry)
                print('CV', dataset, c, cost, balanced, round(scores['macro_f1'], 4), flush=True)
                key = (scores['macro_f1'], -scores['log_loss'])
                if best is None or key > best[0]:
                    best = (key, entry)
        pd.DataFrame(candidates).to_csv(output / 'training_cv_candidates.csv', index=False, encoding='utf-8-sig')
        selected = best[1]
        scaler = StandardScaler().fit(x)
        weights = (group_weights(y, groups) if selected['group_class_balanced'] else np.ones(len(y))) * np.where(y == negative, 1., selected['positive_class_cost'])
        head = LogisticRegression(C=selected['C'], max_iter=3000, random_state=SEED)
        head.fit(scaler.transform(x), y, sample_weight=weights)
        np.savez_compressed(output / 'linear_head.npz', coef=head.coef_, intercept=head.intercept_,
                            scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, class_names=np.asarray(classes))
        source_head = probe_run_root(ROOT, dataset, release) / dataset / 'linear_head.npz'
        with np.load(source_head, allow_pickle=False) as source_weights:
            assert source_weights['class_names'].tolist() == classes
        report = {
            'dataset_id': dataset, 'model_id': 'dinov2_linear_probe', 'class_names': classes,
            'backbone_sha256': plan['backbone_sha256'], 'split_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'seed': SEED, 'selected': selected, 'selection': plan['selection'],
            'train_n': original_n, 'train_views': len(y), 'new_source_images': 0,
            'source_head_sha256': hashlib.sha256(source_head.read_bytes()).hexdigest(),
            'test_reused': True, 'clinical_validation': False, 'label_validation': 'Original source labels; D3 annotations and D4 community labels',
        }
        for split, key in [('val', 'validation'), ('test', 'test')]:
            sx, sy, spaths = arrays[split]
            probability = head.predict_proba(scaler.transform(sx))
            report[key] = evaluate(sy, probability, classes)
            report[key]['sensitivity'] = sensitivity_metrics(report[key]['confusion_matrix'], classes)
            # Baseline evaluation is for same-split comparison, never model fitting.
            baseline = probabilities_from_saved(source_head, sx)
            report['baseline_' + key] = evaluate(sy, baseline, classes)
            report['baseline_' + key]['sensitivity'] = sensitivity_metrics(report['baseline_' + key]['confusion_matrix'], classes)
            pd.DataFrame({'path': spaths, 'group_id': [lookup[tuple(PureWindowsPath(p).parts[-3:])] for p in spaths],
                          'true_label': [classes[i] for i in sy], 'predicted_label': [classes[i] for i in probability.argmax(1)],
                          **{f'probability_{name}': probability[:, i] for i, name in enumerate(classes)}}).to_csv(
                              output / ('validation_predictions.csv' if split == 'val' else 'test_predictions.csv'), index=False, encoding='utf-8-sig')
        write(output / 'report.json', report)
        summary.append(report)
        write(RUN / 'progress.json', {'completed': len(summary), 'expected': 4, 'dataset': dataset, 'updated_at': datetime.now().isoformat()})
        print('DONE', dataset, report['test']['correct'], '/', report['test']['n'], flush=True)
    write(RUN / 'summary.json', [{'dataset': r['dataset_id'], 'test': r['test']} for r in summary])
    write(RUN / 'completion.json', {'completed': len(summary), 'expected': 4, 'failures': [], 'finished_at': datetime.now().isoformat()})
    (RUN / 'training_code_snapshot.py').write_text(Path(__file__).read_text(encoding='utf8'), encoding='utf8')


if __name__ == '__main__':
    main()
