"""Load every released model and compare real single-image inference to test CSVs."""
import gc
import json
from pathlib import Path, PureWindowsPath
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
import numpy as np
import pandas as pd
from PIL import Image
import torch
from shrimp_ml.inference import load_checkpoint, explain_loaded
from shrimp_ml.dino_probe import load_probe, explain_probe
from shrimp_ml.presentation import DATASETS
from shrimp_ml.release import get_release, probe_run_root
from shrimp_ml.study_protocol import official_models


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    release=get_release(ROOT)
    run = ROOT / "experiments" / release["run_id"]
    rows = []
    from shrimp_ml.study_protocol import get_protocol
    plan=get_protocol()
    for dataset in plan['datasets']:
        for model in official_models():
            probe = model == "dinov2_linear_probe"
            cfg=next(c for c in plan['configurations'] if c['dataset_id']==dataset and c['model_id']==model)
            output=(ROOT/cfg['checkpoint']).parent
            saved = pd.read_csv(output / "test_predictions.csv")
            row = saved.iloc[0]
            path = ROOT / plan["data_dirs"][dataset] / Path(*PureWindowsPath(row.path).parts[-3:])
            image = Image.open(path).convert("RGB")
            checkpoint = output / ("linear_head.npz" if probe else "best.pt")
            predictor = load_probe(checkpoint, device) if probe else load_checkpoint(checkpoint, device)
            if device.type == "cuda": torch.cuda.synchronize()
            start = time.perf_counter()
            result = explain_probe(image, predictor, device) if probe else explain_loaded(image, predictor, device)
            if device.type == "cuda": torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            scores = dict(result["probabilities"])
            differences = [abs(float(row["probability_" + label]) - score) for label, score in scores.items()]
            assert result["dataset_id"] == dataset and result["model_id"] == model
            assert result["prediction"] == row.predicted_label, (dataset, model)
            assert max(differences) < 1e-3, (dataset, model, differences)
            assert abs(sum(scores.values()) - 1) < 1e-5
            rows.append({"dataset": dataset, "model": model, "prediction": result["prediction"], "confidence": result["confidence"],
                         "matches_saved_test_prediction": True, "max_probability_difference": max(differences),
                         "has_heatmap": result.get("overlay") is not None, "seconds_one_image_with_explanation": seconds,
                         "image": str(path.relative_to(ROOT))})
            print("PASS", dataset, model, f"{seconds:.3f}s", "prediction/probabilities match", flush=True)
            del predictor, result
            gc.collect()
            if device.type == "cuda": torch.cuda.empty_cache()
    payload = {"tested": len(rows), "device": str(device), "tests": rows,
               "timing_note": "One image per model including explanation, after model load; not a representative latency benchmark or clinical validation."}
    (ROOT / 'reports/KIỂM TRA SUY LUẬN VÀ VÙNG MÀU.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(rows)==15 and all(r["has_heatmap"] for r in rows)
    print("PASS: real model/heatmap inference for all 15 official configurations", flush=True)


if __name__ == "__main__": main()
