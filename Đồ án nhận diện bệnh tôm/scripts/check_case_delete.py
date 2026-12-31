"""Exercise actual deletion on isolated D records and simulate checkbox UI."""
import ast
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
from PIL import Image
from shrimp_ml.casebook import delete_cases, list_cases, save_case
from shrimp_ml.case_table import render_case_table


class Rerun(Exception):
    pass


class UI:
    def __init__(self, selected, confirmed=False, clicked=False, viewing=()):
        self.selected, self.confirmed, self.clicked = selected, confirmed, clicked
        self.viewing = viewing
        self.session_state = {}
        self.column_config = types.SimpleNamespace(CheckboxColumn=lambda *args, **kwargs: None)
        self.errors = []
        self.editor_key = None

    def data_editor(self, frame, **kwargs):
        self.editor_key = kwargs["key"]
        assert kwargs["num_rows"] == "fixed"
        assert set(kwargs["disabled"]) == set(frame.columns) - {"Xem kết quả", "Chọn xóa"}
        assert list(frame.columns)[:2] == ["Xem kết quả", "Chọn xóa"]
        result = frame.copy()
        result.loc[result.index.isin(self.selected), "Chọn xóa"] = True
        result.loc[result.index.isin(self.viewing), "Xem kết quả"] = True
        return result

    def checkbox(self, *args, **kwargs): return self.confirmed
    def button(self, *args, **kwargs): return self.clicked and not kwargs["disabled"]
    def error(self, message): self.errors.append(message)
    def rerun(self): raise Rerun()
    def __getattr__(self, name): return lambda *args, **kwargs: None


def main():
    with tempfile.TemporaryDirectory(dir=ROOT / "work/tmp") as temporary:
        folder = Path(temporary).resolve()
        assert folder.is_relative_to((ROOT / "work/tmp").resolve())
        case_root = folder / "cases"
        checkpoint = folder / "checkpoint.pt"
        checkpoint.write_bytes(b"isolated metadata, not a trained model")
        outside = folder / "keep.txt"
        outside.write_text("must survive", encoding="utf-8")

        def create_case():
            return save_case(
                image=Image.new("RGB", (64, 64)), overlay=Image.new("RGB", (64, 64)),
                image_name="test.jpg", image_sha256="test", result={"prediction": "Healthy", "confidence": 0.6, "probabilities": [("Healthy", 0.6)]},
                dataset_id="test", dataset_name="test", dataset_source_url="", model_id="test", model_name="test", revision="test",
                checkpoint_path=checkpoint, image_quality={"status": "test", "width": 64, "height": 64},
                pond_code="TEST", sample_code="M1", species_recorded="test", root=case_root,
            )

        first, second, third = [create_case() for _ in range(3)]
        first_id, second_id, third_id = [record["case_id"] for record in [first, second, third]]
        for invalid in ["../keep.txt", "", "a" * 31, "A" * 32]:
            try: delete_cases([first_id, invalid], root=case_root)
            except ValueError: pass
            else: raise AssertionError("Invalid ID accepted")
            assert len(list_cases(case_root)) == 3
        # A valid UUID with mismatching metadata must block the whole selection.
        case_file = case_root / second_id / "case.json"
        content = json.loads(case_file.read_text(encoding="utf-8"))
        case_file.write_text(json.dumps(dict(content, case_id="0" * 32)), encoding="utf-8")
        try: delete_cases([first_id, second_id], root=case_root)
        except ValueError: pass
        else: raise AssertionError("Mismatching case accepted")
        assert (case_root / first_id).is_dir()
        case_file.write_text(json.dumps(content), encoding="utf-8")
        nested = case_root / second_id / "unexpected"
        nested.mkdir()
        try: delete_cases([first_id, second_id], root=case_root)
        except ValueError: pass
        else: raise AssertionError("Unexpected directory accepted")
        assert (case_root / first_id).is_dir()
        nested.rmdir()
        assert delete_cases([], root=case_root) == {"deleted": [], "errors": {}}

        previous = sys.modules.get("streamlit")
        try:
            # Table is reordered and filtered: full UUIDs must still select correctly.
            records = [third, first]
            # View checkboxes return the full IDs in displayed order without
            # selecting deletion or changing any persisted record.
            ui = UI([], confirmed=True, clicked=True, viewing=[first_id, third_id])
            sys.modules["streamlit"] = ui
            assert render_case_table(records, root=case_root) == [third_id, first_id]
            assert len(list_cases(case_root)) == 3
            ui = UI([], viewing=[second_id])
            sys.modules["streamlit"] = ui
            assert render_case_table(records, root=case_root) == []
            for selected, confirmed in [([], True), ([first_id], False)]:
                ui = UI(selected, confirmed, clicked=True)
                sys.modules["streamlit"] = ui
                render_case_table(records, root=case_root)
                assert len(list_cases(case_root)) == 3
            ui = UI([first_id], confirmed=True, clicked=True)
            ui.session_state["lookup_cases"] = {"D1": first_id, "D2": second_id}
            sys.modules["streamlit"] = ui
            try: render_case_table(records, root=case_root)
            except Rerun: pass
            else: raise AssertionError("UI did not refresh")
            assert not ui.errors
            assert not (case_root / first_id).exists()
            assert (case_root / second_id / "case.json").is_file()
            assert (case_root / third_id / "original.jpg").is_file()
            assert ui.session_state["lookup_cases"] == {"D2": second_id}
            assert ui.session_state["case_delete_notice"]["deleted_count"] == 1
        finally:
            if previous is None: sys.modules.pop("streamlit", None)
            else: sys.modules["streamlit"] = previous

        # Disk failure is explicit and does not suppress successful other cases.
        import shutil
        real_delete = shutil.rmtree
        def fail_one(path):
            if Path(path).name == second_id: raise PermissionError("test locked folder")
            return real_delete(path)
        with patch("shrimp_ml.casebook.shutil.rmtree", side_effect=fail_one):
            outcome = delete_cases([second_id, third_id, third_id], root=case_root)
        assert outcome["deleted"] == [third_id] and second_id in outcome["errors"]
        assert (case_root / second_id).is_dir()
        assert delete_cases([second_id], root=case_root)["deleted"] == [second_id]
        assert list_cases(case_root) == [] and not list(case_root.iterdir())
        assert checkpoint.is_file() and outside.read_text(encoding="utf-8") == "must survive"

    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8-sig"))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render_case_table" for node in ast.walk(tree))
    print("PASS: isolated real deletions, full UUID selection after filter/reorder, confirmation/empty guards, JSON/photos/HTML removal, session cleanup, invalid IDs/mismatched metadata/unexpected directory rejected, partial disk errors reported, unrelated files preserved; UI simulated, no real history deleted")


if __name__ == "__main__": main()
