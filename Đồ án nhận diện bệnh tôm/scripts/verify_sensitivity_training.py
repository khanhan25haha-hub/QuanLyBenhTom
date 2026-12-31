"""Independently audit all 24 trained candidates and document release eligibility."""
from pathlib import Path, PureWindowsPath
from datetime import datetime
import sys
import json
import hashlib
import html
import gc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from shrimp_ml.sensitivity import sensitivity_metrics
from shrimp_ml.inference import load_checkpoint, predict_loaded, explain_loaded
from shrimp_ml.dino_probe import load_probe, explain_probe
from shrimp_ml.model_zoo import MODEL_IDS
from shrimp_ml.presentation import DATASETS, label_name

RUN = ROOT / 'experiments/do_nhay_2026-11-29'
PROBES = ROOT / 'experiments/dinov2_do_nhay_2026-11-29'
SOURCE = ROOT / 'experiments/huan_luyen_diem_anh_2026-11-25'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def key(path):
    return tuple(PureWindowsPath(str(path)).parts[-3:])


def audit_predictions(path, report, classes, manifest, split):
    frame = pd.read_csv(path, keep_default_na=False)
    targets = [classes.index(x) for x in frame.true_label]
    predictions = [classes.index(x) for x in frame.predicted_label]
    probability = frame[[f'probability_{c}' for c in classes]].to_numpy(float)
    assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
    assert np.max(abs(probability.sum(axis=1) - 1)) < 1e-5
    assert np.array_equal(probability.argmax(axis=1), predictions)
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(classes)))).tolist()
    assert matrix == report['confusion_matrix']
    assert abs(accuracy_score(targets, predictions) - report['accuracy']) < 1e-10
    assert abs(f1_score(targets, predictions, labels=list(range(len(classes))), average='macro', zero_division=0) - report['macro_f1']) < 1e-10
    expected = {key(row.output_path): row for row in manifest.itertuples() if row.split == split and row.status == 'included'}
    assert len(frame) == len(expected) and len({key(p) for p in frame.path}) == len(expected)
    for row in frame.itertuples():
        reference = expected[key(row.path)]
        assert reference.class_name == row.true_label and reference.group_id == row.group_id
    return frame


def gate(new, old, classes, changed, new_loss=None, old_loss=None):
    new_s = sensitivity_metrics(new['confusion_matrix'], classes)
    old_s = sensitivity_metrics(old['confusion_matrix'], classes)
    reasons = []
    if not changed:
        reasons.append('Giữ epoch nguồn; chưa có trọng số mới tốt hơn')
    if new['macro_f1'] + 1e-10 < old['macro_f1']:
        reasons.append('Macro-F1 validation giảm')
    for field in ['positive_label_macro_recall', 'positive_detection_recall', 'negative_specificity']:
        if new_s[field] + 1e-10 < old_s[field]:
            reasons.append('Validation giảm: ' + field)
    strict = new['macro_f1'] > old['macro_f1'] + 1e-6 or any(new_s[k] > old_s[k] + 1e-6 for k in ['positive_label_macro_recall', 'positive_detection_recall', 'negative_specificity'])
    if new_loss is not None and old_loss is not None:
        strict = strict or new_loss < old_loss - 1e-4
    if not strict:
        reasons.append('Chưa có cải thiện validation rõ theo tiêu chí đã đo')
    return not reasons, reasons, new_s, old_s


def main():
    assert read(RUN / 'completion.json')['completed'] == 20
    assert not read(RUN / 'completion.json')['failures']
    assert read(PROBES / 'completion.json')['completed'] == 4
    assert not read(PROBES / 'completion.json')['failures']
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    release_plan = read(PROBES / 'plan.json')['source_demo_release']
    rows, probes_audit, case_predictions = [], [], []
    sources = read(ROOT / 'reports/thu_anh_internet_2026-11-29/sources.json')
    for dataset in release_plan['datasets']:
        manifest_path = ROOT / 'reports' / f'{dataset}_split_manifest.csv'
        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        included = manifest[manifest.status.eq('included')]
        assert included.groupby('group_id').split.nunique().max() == 1
        assert included.groupby('sha256').split.nunique().max() == 1
        for model in [*MODEL_IDS, 'dinov2_linear_probe']:
            probe = model == 'dinov2_linear_probe'
            directory = PROBES / dataset if probe else RUN / dataset / model
            report = read(directory / ('report.json' if probe else 'test_report.json'))
            classes = report['class_names']
            assert report['dataset_id'] == dataset and report['model_id'] == model
            if probe:
                assert report['split_manifest_sha256'] == sha(manifest_path)
                current, baseline = report['validation'], report['baseline_validation']
                test, old_test = report['test'], report['baseline_test']
                changed = sha(directory / 'linear_head.npz') != report['source_head_sha256']
                eligible, reasons, val_s, old_val_s = gate(current, baseline, classes, changed, current['log_loss'], baseline['log_loss'])
            else:
                assert report['data_audit']['manifest_sha256'] == sha(manifest_path)
                current, baseline = report['validation_metrics'], report['baseline_validation_metrics']
                test, old_test = report, read(SOURCE / dataset / model / 'test_report.json')
                assert report['source_checkpoint_sha256'] == sha(SOURCE / dataset / model / 'best.pt')
                eligible, reasons, val_s, old_val_s = gate(current, baseline, classes, report['best_epoch'] > 0, report['validation_nll'], float(pd.read_csv(directory / 'history.csv').iloc[0].val_loss))
            test_s = sensitivity_metrics(test['confusion_matrix'], classes)
            old_test_s = sensitivity_metrics(old_test['confusion_matrix'], classes)
            # Reused-test review is a regression guard, not an independent
            # evaluation or a search over upload confidence.
            if test['macro_f1'] + 1e-10 < old_test['macro_f1']:
                reasons.append('Macro-F1 trên test nghiên cứu dùng lại giảm')
                eligible = False
            for field in ['positive_label_macro_recall', 'positive_detection_recall', 'negative_specificity']:
                if test_s[field] + 1e-10 < old_test_s[field]:
                    reasons.append('Test nghiên cứu dùng lại giảm: ' + field)
                    eligible = False
            val_frame = audit_predictions(directory / 'validation_predictions.csv', current, classes, manifest, 'val')
            frame = audit_predictions(directory / 'test_predictions.csv', test, classes, manifest, 'test')
            checkpoint = directory / ('linear_head.npz' if probe else 'best.pt')
            predictor = load_probe(checkpoint, device) if probe else load_checkpoint(checkpoint, device)
            first = frame.iloc[0]
            path = ROOT / 'data/processed' / dataset / Path(*key(first.path))
            with Image.open(path) as image:
                result = explain_probe(image.convert('RGB'), predictor, device) if probe else explain_loaded(image.convert('RGB'), predictor, device)
            scores = dict(result['probabilities'])
            max_difference = max(abs(scores[c] - float(first[f'probability_{c}'])) for c in classes)
            assert result['prediction'] == first.predicted_label and max_difference < .001
            probes_audit.append({'dataset': dataset, 'model': model, 'max_probability_difference': max_difference, 'checkpoint_sha256': sha(checkpoint), 'has_heatmap': result.get('overlay') is not None, 'validation_rows': len(val_frame), 'test_rows': len(frame)})
            for source in sources:
                path = ROOT / 'reports/thu_anh_internet_2026-11-29' / source['file']
                with Image.open(path) as image:
                    result = explain_probe(image.convert('RGB'), predictor, device) if probe else predict_loaded(image.convert('RGB'), predictor, device)
                case_predictions.append({'dataset': dataset, 'model': model, 'image': source['id'], 'reference_label': source['expected'], 'prediction': result['prediction'], 'confidence': result['confidence'], 'probabilities': result['probabilities'], 'label_supported': source['expected'] in classes, 'clinical_confirmation': source.get('clinical_confirmation', 'source caption only'), 'mixed_image': source.get('mixed', False), 'used_for_training_or_selection': False})
            rows.append({'dataset': dataset, 'model': model, 'correct': int(np.trace(test['confusion_matrix'])), 'n': int(np.asarray(test['confusion_matrix']).sum()), 'accuracy': test['accuracy'], 'old_accuracy': old_test['accuracy'], 'macro_f1': test['macro_f1'], 'old_macro_f1': old_test['macro_f1'], 'validation_macro_f1': current['macro_f1'], 'baseline_validation_macro_f1': baseline['macro_f1'], 'validation_sensitivity': val_s, 'baseline_validation_sensitivity': old_val_s, 'test_sensitivity': test_s, 'baseline_test_sensitivity': old_test_s, 'eligible_for_reviewed_release': eligible, 'reasons': reasons, 'best_epoch': report.get('best_epoch'), 'report': str(directory.relative_to(ROOT))})
            print('VERIFIED', dataset, model, rows[-1]['correct'], '/', rows[-1]['n'], 'eligible', eligible, flush=True)
            del predictor, result
            gc.collect()
            torch.cuda.empty_cache()
    evidence = {'verified_at': datetime.now().isoformat(), 'models': 24, 'cnn': 20, 'probes': 4, 'rows': rows, 'real_inference': probes_audit, 'clinical_validation': False, 'new_source_images': 0, 'source_demo_release': release_plan, 'release_decision': 'Pending explicit recorded review; this script never activates a release', 'test_policy': 'Fixed reused research test reviewed for regression; no unbiased external performance claim'}
    (RUN / 'KIỂM CHỨNG ĐỘ NHẠY.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf8')
    (RUN / 'THỬ ẢNH NGOÀI SAU HUẤN LUYỆN.json').write_text(json.dumps(case_predictions, ensure_ascii=False, indent=2), encoding='utf8')
    flat = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} | {'missed_as_negative': row['test_sensitivity']['missed_as_negative'], 'false_alarms': row['test_sensitivity']['false_alarms'], 'positive_label_macro_recall': row['test_sensitivity']['positive_label_macro_recall'], 'negative_specificity': row['test_sensitivity']['negative_specificity'], 'reasons': '; '.join(row['reasons'])} for row in rows]
    pd.DataFrame(flat).to_csv(RUN / 'KẾT QUẢ 24 MÔ HÌNH.csv', index=False, encoding='utf-8-sig')
    e = lambda s: html.escape(str(s), quote=True)
    def table(headers, records):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in row)+'</tr>' for row in records)+'</tbody></table></div>'
    parts = ['''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Huấn luyện giảm bỏ sót bệnh</title><style>body{font:16px/1.6 system-ui;max-width:1400px;margin:auto;padding:24px;background:#09202b;color:#effafa}h1,h2{color:#68e0cb}a{color:#a3d2ff}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #345260;padding:9px;text-align:left}th{background:#183b48}.scroll{overflow:auto}.note{background:#3e3420;padding:18px;border-radius:12px}</style><h1>Đợt huấn luyện giảm bỏ sót · 29/11/2026</h1><p>20 CNN (5 kiến trúc × 4 bộ riêng) và 4 đầu DINOv2 đã chạy và kiểm chứng. Backbone DINOv2 giữ cố định; đầu phân loại học lại. Không có ảnh nguồn mới được thêm và không có bệnh mới đủ nhãn được đưa vào.</p><p class="note">Không ép ảnh khỏe thành bệnh. Mô hình chỉ học nhãn hiện có; D3 là chú thích đốm trắng, D4 là nhãn cộng đồng. Test là tập nghiên cứu dùng lại; các chỉ số dưới đây không phải độ đúng chẩn đoán trên mọi ảnh Internet hay khả năng phát hiện mọi dấu hiệu nhỏ.</p><h2>Phương pháp</h2><p>CNN: tiếp tục từ trọng số 25/11, giữ nhãn âm tính, tối đa 4 epoch, dừng sớm sau tối thiểu 3. Loss phân lớp cộng loss nhị phân trọng số 0,25, chi phí nhãn dương 1,5. Crop train nhẹ 0,85–1,0 giữ RGB và tiền cảnh thẳng hàng. Chọn checkpoint bằng Macro-F1 validation rồi NLL; epoch 0 được giữ nếu chưa cải thiện. DINOv2: chọn đầu bằng CV theo nhóm trong train, so sánh chi phí dương 1/1,5; D3 giữ tăng cường chỉ trong train. Không dùng ảnh người dùng để huấn luyện hoặc chọn mô hình.</p><h2>Kết quả từng mô hình</h2>''']
    parts.append(table(['Bộ', 'Mô hình', 'Đúng / tổng', 'Accuracy cũ → mới', 'Macro-F1 cũ → mới', 'Bỏ sót thành nhãn âm tính', 'Báo nhầm bệnh trên nhãn âm tính', 'Đủ tiêu chí xem xét thay'], [(DATASETS[r['dataset']]['title'], r['model'], f"{r['correct']}/{r['n']}", f"{r['old_accuracy']:.2%} → {r['accuracy']:.2%}", f"{r['old_macro_f1']:.2%} → {r['macro_f1']:.2%}", f"{r['test_sensitivity']['missed_as_negative']}/{r['test_sensitivity']['positive_samples']}", f"{r['test_sensitivity']['false_alarms']}/{r['test_sensitivity']['negative_samples']}", 'Có, cần ghi nhận quyết định' if r['eligible_for_reviewed_release'] else 'Không') for r in rows]))
    parts.append('<h2>Kiểm tra lại ảnh từng bị nhầm</h2><p>Chỉ để tìm lỗi; không dùng để chọn checkpoint. Ảnh Taura gần trùng train D4; ảnh CFIA gồm cả bệnh và đối chứng khỏe; ảnh người dùng chưa có xác nhận xét nghiệm. Không cộng thành accuracy ngoài nguồn.</p>')
    parts.append(table(['Bộ', 'Mô hình', 'Ảnh', 'Nhãn tham chiếu', 'Dự đoán', 'Điểm'], [(DATASETS[r['dataset']]['title'], r['model'], r['image'], label_name(r['reference_label']), label_name(r['prediction']), f"{r['confidence']:.2%}") for r in case_predictions if (r['dataset'] == 'tiger_shrimp_bd' and r['image'] == 'user_reported_yellow_head') or (r['dataset'] == 'whiteleg_external' and r['image'] == 'imnv_naca')]))
    parts.append('<h2>Điều kiện thay bản demo</h2><p>Phải có thay đổi trọng số và cải thiện validation, đồng thời không giảm Macro-F1, recall nhãn dương, khả năng phát hiện dương tính hoặc specificity nhãn âm tính trên validation. Test nghiên cứu dùng lại được rà để chặn hồi quy trên các chỉ số này; vì đã được xem lại nên không phải tập kiểm định độc lập. Không chọn theo phần trăm tự tin trên ảnh tải lên.</p>')
    parts.append(table(['Bộ', 'Mô hình', 'Lý do chưa thay'], [(DATASETS[r['dataset']]['title'], r['model'], '; '.join(r['reasons']) or 'Đủ tiêu chí kiểm tra; xem quyết định cập nhật riêng') for r in rows]))
    parts.append('''<h2>Bằng chứng</h2><ul><li><a href="KIỂM CHỨNG ĐỘ NHẠY.json">Kiểm chứng đầy đủ, hash và suy luận thật</a></li><li><a href="KẾT QUẢ 24 MÔ HÌNH.csv">Bảng 24 mô hình</a></li><li><a href="THỬ ẢNH NGOÀI SAU HUẤN LUYỆN.json">96 dự đoán ảnh ngoài và phân bố điểm</a></li><li><a href="plan.json">Kế hoạch CNN</a></li><li><a href="../dinov2_do_nhay_2026-11-29/plan.json">Kế hoạch DINOv2</a></li></ul><p>Để học dấu hiệu sớm và bệnh mới cần ảnh đúng loài, nhãn xác minh, mức độ bệnh và vùng tổn thương do chuyên môn gán; chia tập theo nguồn/ao/cá thể. Nhân bản ảnh hoặc xóa nhãn khỏe không bổ sung bằng chứng cho khả năng này. <a href="https://inspection.canada.ca/en/animal-health/aquatic-animals/diseases/reportable-diseases/white-spot-disease/fact-sheet">CFIA ghi nhận không phải cá thể nhiễm WSSV nào cũng có dấu hiệu nhìn thấy</a>.</p></html>''')
    (RUN / 'KẾT QUẢ HUẤN LUYỆN GIẢM BỎ SÓT.html').write_text(''.join(parts), encoding='utf8')
    print('COMPLETE: 24 candidates, original splits, actual inference and 96 diagnostic predictions verified', flush=True)


if __name__ == '__main__':
    main()
