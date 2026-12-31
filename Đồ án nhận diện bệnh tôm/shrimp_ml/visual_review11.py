"""Separate visual review priorities from classifier scores."""
from pathlib import Path
import json
import streamlit as st
from .presentation import label_name

SETS = {'tiger_shrimp_bd':'D1','whiteleg_external':'D2'}
CONTROL = {'Healthy', 'D4_Healthy'}

def review(dataset, image):
    if dataset not in SETS:
        return
    from .view13 import render
    render(SETS[dataset], image)

def scores(probabilities, chart, make_frame, render_chart):
    results = sorted(probabilities,key=lambda x:-x[1])
    disease = [(k,p) for k,p in results if k not in CONTROL]
    if chart and disease:
        render_chart(make_frame(disease))
    for k,p in results:
        if k in CONTROL:
            st.caption(f'Đối chứng · Nhãn khỏe theo dữ liệu học · {p:.2%} — giữ nguyên điểm gốc, tách khỏi biểu đồ bệnh.')

@st.cache_resource(max_entries=2, show_spinner=False)
def load_head(root, key, digest):
    from .advanced11 import h, netfor, models, joblib
    path = root/(key+'.joblib')
    if key not in models or h(path)!=digest:
        raise ValueError("Sai mã kiểm tra mô hình")
    obj = joblib.load(path)
    if obj['manifest']!=h(root/'manifest.csv') or obj['model']!=key:
        raise ValueError("Sai phiên bản dữ liệu")
    return netfor(key),obj

def extra(dataset, image, probabilities):
    if dataset not in SETS:
        return
    root=Path(__file__).resolve().parents[1]/'models/nang_cao_11'/SETS[dataset]
    if not (root/'results.csv').exists():
        return
    with st.expander('Đối chiếu với mô hình nâng cao · đợt 11'):
        from .advanced11 import features,transform,read
        lock=json.loads((root/'lock.json').read_text())
        key=lock['winner']
        digest=next(x['sha'] for x in lock['models'] if x['model']==key)
        net,obj=load_head(root,key,digest)
        x=features(key,net,[{'image':image}])
        p=obj['clf'].predict_proba(transform(x,obj['view']))[0]
        pred=dict(zip(obj['classes'],p))
        test=next(x for x in read(root/'results.csv') if x['model']==key)
        st.caption(f"{key} · chọn trên tập validation · đúng {test['test']}/{test['test_n']} ảnh kiểm tra và {test['new']}/{test['new_n']} ảnh ngoài mới. Kết quả chính và nhật ký vẫn dùng mô hình gốc.")
        if max(pred,key=pred.get)!=max(probabilities,key=lambda x:x[1])[0]:
            st.warning('Hai mô hình chọn nhãn khác nhau. Cần đối chiếu lại ảnh.')
        st.dataframe([{'Nhãn':label_name(k),'Gốc':f'{a:.2%}','Nâng cao':f'{pred[k]:.2%}'} for k,a in sorted(probabilities,key=lambda x:(x[0] in CONTROL,-x[1]))],hide_index=True,width='stretch')
