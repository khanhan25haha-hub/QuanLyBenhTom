"""Choose one CNN per dataset by saved validation scores, never test accuracy."""
import csv
import json
import math
from pathlib import Path


def recommend_model(report_root: Path, dataset_id: str, candidates: list[str], extra_reports: dict[str, Path] | None = None) -> tuple[str, str]:
    scored = []
    for model in sorted(candidates):
        directory = report_root / dataset_id / model
        try:
            report_path = (extra_reports or {}).get(model, directory / 'test_report.json')
            report = json.loads(report_path.read_text(encoding='utf8'))
            if report.get('dataset_id') != dataset_id or report.get('model_id') != model:
                continue
            score = report.get('validation_macro_f1')
            loss = report.get('validation_nll', report.get('validation', {}).get('log_loss'))
            if score is None and model in (extra_reports or {}):
                score = report.get('validation', {}).get('macro_f1')
            if score is None:
                history = directory / 'history.csv'
                if not history.is_file():
                    continue
                with history.open(encoding='utf-8-sig') as handle:
                    rows = list(csv.DictReader(handle))
                row = next((r for r in rows if int(r['epoch']) == int(report['best_epoch'])), None)
                if row is None:
                    continue
                score = row['val_macro_f1']
                loss = row.get('val_loss')
            score = float(score)
            if math.isfinite(score) and 0 <= score <= 1:
                loss = float(loss) if loss is not None else float('inf')
                if not math.isfinite(loss) or loss < 0:
                    loss = float('inf')
                scored.append((score, loss, model))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    if scored:
        _, _, model = min(scored, key=lambda item: (-item[0], item[1], item[2]))
        return model, 'validation_macro_f1'
    # A working fallback is explicitly unranked if no compatible validation report exists.
    if candidates:
        return ('mobilenet_v3_small' if 'mobilenet_v3_small' in candidates else sorted(candidates)[0]), 'fallback_no_validation'
    return '', 'unavailable'
