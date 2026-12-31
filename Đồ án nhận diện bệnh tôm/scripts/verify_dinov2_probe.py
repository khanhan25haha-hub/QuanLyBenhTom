"""Check saved DINOv2 reports against immutable prediction rows and source hashes."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from shrimp_ml.dino_probe import PROBE_ROOT
from shrimp_ml.paths import REPORT_ROOT, ROOT


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    summaries = []
    for folder in sorted(PROBE_ROOT.iterdir()):
        if not folder.is_dir() or not (folder / "report.json").is_file():
            continue
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        dataset_id = report["dataset_id"]
        assert dataset_id == folder.name
        assert report["backbone_sha256"] == sha256(
            ROOT / "work" / "torch_cache" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
        )
        assert report["split_manifest_sha256"] == sha256(REPORT_ROOT / f"{dataset_id}_split_manifest.csv")
        with np.load(folder / "linear_head.npz", allow_pickle=False) as head:
            assert head["class_names"].tolist() == report["class_names"]
        choices = pd.read_csv(folder / "validation_candidates.csv")
        selected = choices.sort_values(["macro_f1", "log_loss"], ascending=[False, True]).iloc[0]
        assert float(selected.C) == report["selected"]["C"]
        assert selected.class_weight == report["selected"]["class_weight"]
        predictions = pd.read_csv(folder / "test_predictions.csv")
        assert len(predictions) == report["test"]["n"]
        assert predictions.path.str.startswith(f"data\\processed\\{dataset_id}\\test\\").all()
        names = report["class_names"]
        assert predictions.true_label.isin(names).all() and predictions.predicted_label.isin(names).all()
        probs = predictions[["probability_" + name for name in names]].to_numpy()
        assert np.allclose(probs.sum(axis=1), 1, atol=1e-6)
        assert [names[i] for i in probs.argmax(axis=1)] == predictions.predicted_label.tolist()
        y = predictions.true_label.map({name: i for i, name in enumerate(names)}).to_numpy()
        p = predictions.predicted_label.map({name: i for i, name in enumerate(names)}).to_numpy()
        assert int((y == p).sum()) == report["test"]["correct"]
        assert abs(accuracy_score(y, p) - report["test"]["accuracy"]) < 1e-12
        assert abs(f1_score(y, p, average="macro") - report["test"]["macro_f1"]) < 1e-12
        assert confusion_matrix(y, p, labels=range(len(names))).tolist() == report["test"]["confusion_matrix"]
        summaries.append({"dataset": dataset_id, "correct": report["test"]["correct"],
                          "n": report["test"]["n"], "accuracy": report["test"]["accuracy"]})
    assert len(summaries) == 3
    (PROBE_ROOT / "verification.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
