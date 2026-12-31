"""Check label routing, rendering and persisted guidance without model inference."""
import ast
import copy
import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime  # keep temporary files on D
from PIL import Image
from shrimp_ml.action_guidance import get_action_guidance, guidance_html, render_action_guidance, VERSION
from shrimp_ml.casebook import save_case, update_observation, update_review, _render_report
from shrimp_ml.presentation import LABELS


def main():
    calls = []
    class UI:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append((name, args))
                return self
            return call
    previous = sys.modules.get("streamlit")
    sys.modules["streamlit"] = UI()
    try:
        for label in [*LABELS, "unknown"]:
            guide = get_action_guidance(label)
            assert guide["prediction"] == label and guide["version"] == VERSION
            assert all(guide[key] for key in ["medicines", "water", "confirm", "immediate", "sources"])
            assert len(guide["water_checks"]) == 3
            assert all(source["url"].startswith("https://") for source in guide["sources"])
            assert json.loads(json.dumps(guide, ensure_ascii=False)) == guide
            render_action_guidance(label)
            markup = guidance_html(guide)
            assert "Hướng xử lý đề xuất" in markup
            assert all(source["url"].replace("&", "&amp;") in markup for source in guide["sources"])
        assert len([call for call in calls if call[0] == "warning"]) == len(LABELS) + 1
    finally:
        if previous is None: sys.modules.pop("streamlit", None)
        else: sys.modules["streamlit"] = previous

    assert get_action_guidance("BG")["medicines"] == get_action_guidance("Black Gill")["medicines"]
    for label in ["WSSV", "BG_WSSV"]:
        assert "chưa có thuốc điều trị đặc hiệu" in get_action_guidance(label)["medicines"][0]
    assert "chưa có phương pháp điều trị đặc hiệu" in get_action_guidance("Yellow Head")["medicines"][0]
    assert "chưa xác nhận WSSV" in " ".join(get_action_guidance("White_Spot_Annotated")["immediate"])
    assert "không có nghĩa tôm khỏe" in " ".join(get_action_guidance("No_White_Spot_Annotated")["immediate"])
    assert get_action_guidance("Healthy")["title"] != get_action_guidance("WSSV")["title"]
    guide = get_action_guidance("WSSV")
    guide["water_checks"][0]["Thông số"] = "changed"
    assert get_action_guidance("WSSV")["water_checks"][0]["Thông số"] != "changed"
    guide["title"] = '<script>alert("test")</script>'
    assert "<script>" not in guidance_html(guide)

    with tempfile.TemporaryDirectory(dir=ROOT / "work/tmp") as temporary:
        folder = Path(temporary)
        checkpoint = folder / "metadata_only.pt"
        checkpoint.write_bytes(b"test metadata; not a trained model")
        for label in LABELS:
            record = save_case(
                image=Image.new("RGB", (100, 100)), overlay=None, image_name="test.png",
                image_sha256="test", result={"prediction": label, "confidence": 0.7, "probabilities": [(label, 0.7)]},
                dataset_id="test", dataset_name="test", dataset_source_url="", model_id="test", model_name="test",
                revision="test", checkpoint_path=checkpoint,
                image_quality={"status": "test", "width": 100, "height": 100},
                pond_code="A01", sample_code="test", species_recorded="Chưa xác định", root=folder / "cases",
            )
            case_dir = folder / "cases" / record["case_id"]
            stored = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
            assert stored["action_guidance"] == get_action_guidance(label)
            assert "Hướng xử lý đề xuất" in (case_dir / "report.html").read_text(encoding="utf-8")
            old = copy.deepcopy(record)
            del old["action_guidance"]
            assert "Hướng xử lý đề xuất" in _render_report(old, case_dir)
            assert "action_guidance" not in old  # backward compatibility is read-only
            record["action_guidance"]["version"] = "snapshot-test"
            (case_dir / "case.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            updated = update_observation(record["case_id"], pond_code="A02", sample_code="M02", species_recorded="Tôm sú", observation_note="test", root=folder / "cases")
            reviewed = update_review(record["case_id"], "Đề nghị xét nghiệm", "test", root=folder / "cases")
            assert updated["action_guidance"]["version"] == reviewed["action_guidance"]["version"] == "snapshot-test"
            assert "snapshot-test" in (case_dir / "report.html").read_text(encoding="utf-8")

    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8-sig"))
    result_function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "render_result")
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render_action_guidance" for node in ast.walk(result_function))
    pixel_tree = ast.parse((ROOT / "shrimp_ml/pixel_panel.py").read_text(encoding="utf-8-sig"))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render_action_guidance" for node in ast.walk(pixel_tree))
    print(f"PASS: all {len(LABELS)} labels + unknown, conditional medication/water guidance, source links, UI renderer, HTML escaping, saved JSON/HTML, old records and immutable snapshots; no clinical validation claimed")


if __name__ == "__main__":
    main()
