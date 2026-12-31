"""Check score integrity/species boundaries and real result-table filtering."""
from pathlib import Path
import sys
import io
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shrimp_ml import runtime
from shrimp_ml.prediction_catalog import prediction_catalog
from shrimp_ml.whiteleg_catalog import WHITELEG_DISEASES
from shrimp_ml.reference_catalog import TIGER_DISEASES


def widget(items, name):
    return next(w for w in items if w.label == name)


def main():
    whiteleg_scores = [('D4_WSSV', .4), ('D4_TSV', .3), ('D4_IMNV', .2), ('D4_Healthy', .1)]
    whiteleg = prediction_catalog('whiteleg_external', whiteleg_scores)
    tiger = prediction_catalog('tiger_shrimp_bd', [('WSSV', .4), ('Black Gill', .3), ('Yellow Head', .2), ('Healthy', .1)])
    assert len(whiteleg) == len(WHITELEG_DISEASES) + 1 and len(tiger) == len(TIGER_DISEASES)
    assert {r['code'] for r in whiteleg} == {r['code'] for r in WHITELEG_DISEASES} | {'Healthy'}
    assert {r['code'] for r in tiger} == {r['code'] for r in TIGER_DISEASES}
    assert sum(r['model_score'] is not None for r in whiteleg) == 4
    assert {r['model_label']: r['model_score'] for r in whiteleg if r['model_label']} == {label: score * 100 for label, score in whiteleg_scores}
    for code in ['AHPND', 'EHP', 'YHV1', 'BG', 'WFS', 'VIBRIO', 'IHHNV']:
        assert next(r for r in whiteleg if r['code'] == code)['model_score'] is None
    assert next(r for r in tiger if r['code'] == 'YHV1')['model_score'] == 20
    assert prediction_catalog('shrimp_web_curated', [('White_Spot_Annotated', 1.)]) == []
    extended = prediction_catalog('whiteleg_external', whiteleg_scores + [('New_unmapped_label', .01)])
    assert next(r for r in extended if r['code'] == 'New_unmapped_label')['model_score'] == 1.

    import torch
    from streamlit.testing.v1 import AppTest
    torch.set_num_threads(4)
    path = next((ROOT / 'data/versions/D2_ra_soat_2026-12-01/test/D4_Healthy').glob('*'))
    upload = io.BytesIO(path.read_bytes())
    upload.name = 'kiem_tra_bang_benh.jpg'
    files=[]
    def controlled(label,*args,**kw):
        return files if label=="Ảnh tôm cần phân tích" else None
    with patch("streamlit.file_uploader",side_effect=controlled), patch("shrimp_ml.casebook.list_cases",return_value=[]), patch("shrimp_ml.casebook.save_case",side_effect=AssertionError("No history writes")) as store:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        widget(app.toggle,"Tự lưu khi có dự đoán").set_value(False).run()
        widget(app.toggle,"Chọn bộ dữ liệu thủ công").set_value(True).run()
        widget(app.selectbox,"Bộ dữ liệu").select("whiteleg_external").run()
        files.append(upload)
        app.run()
        def table():
            assert not app.exception,[e.message for e in app.exception]
            return next(f.value for f in app.dataframe if "Khả năng dự đoán" in f.value.columns)
        full=table().copy()
        assert len(full)==4 and full["Điểm mô hình (%)"].notna().all()
        assert abs(full["Điểm mô hình (%)"].sum()-100)<1e-4
        assert full["Tài liệu nguồn"].str.startswith("https://").all()
        assert set(widget(app.radio,"Nhóm bệnh cần xem").options)=={"Tất cả","Hoại tử cơ","Taura","Đốm trắng","Nhãn khỏe"}
        widget(app.radio,"Nhóm bệnh cần xem").set_value("Taura").run()
        assert len(table())==1 and "TSV" in table().iloc[0]["Bệnh / dấu hiệu"]
        widget(app.radio,"Nhóm bệnh cần xem").set_value("Tất cả").run()
        widget(app.text_input,"Tìm bệnh trong kết quả").set_value("IMNV").run()
        assert len(table())==1 and "IMNV" in table().iloc[0]["Bệnh / dấu hiệu"]
        widget(app.text_input,"Tìm bệnh trong kết quả").set_value("phân trắng").run()
        assert not app.exception and any("Không tìm thấy mục" in e.value for e in app.info)
        assert not any("Khả năng dự đoán" in f.value.columns for f in app.dataframe)
        widget(app.text_input,"Tìm bệnh trong kết quả").set_value("").run()
        assert table().equals(full)
        store.assert_not_called()
    print("PASS: D2 real scores retained after trained-label search, no out-of-scope scores or history writes")


if __name__=="__main__": main()
