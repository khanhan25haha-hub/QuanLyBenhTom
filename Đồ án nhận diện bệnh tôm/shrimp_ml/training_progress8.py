"""Theo dõi huấn luyện trong ứng dụng Streamlit của đồ án."""
from pathlib import Path
import csv,json,os,time,subprocess,sys
import streamlit as st
MODELS={'dinov2_linear_probe':'DINOv2','resnet18':'ResNet18','efficientnet_b0':'EfficientNet-B0','densenet121':'DenseNet121','vgg16_bn':'VGG16-BN'}

def load(p):
    try:
        return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        return {}

def enqueue(root):
    # Một yêu cầu đã tạo trên máy chủ. Trình duyệt không truyền lệnh hoặc đường dẫn.
    flag=root/'queue9.ready'
    if flag.exists() and (root/'next9.py').exists():
        try:
            flag.rename(root/'queue9.started')
        except OSError:
            return
        try:
            with (root/'queue9.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-B','-u',str(root/'next9.py')],cwd=root.parents[1],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            (root/'worker9.txt').write_text(str(p.pid))
        except OSError:
            (root/'queue9.error').touch()

@st.fragment(run_every=10)
def show_training(project):
    base=Path(project)/'experiments/nang_cao_3x5_v8'
    if not base.is_dir():return
    enqueue(base)
    with st.container(border=True):
        st.markdown('#### Tiến độ huấn luyện trên máy')
        for part in [8,9]:
            root=base if part==8 else base/'dot9'
            if part==9 and not (root/'ft_plus').exists():
                if (base/'queue9.error').exists():st.error('Không khởi động được lượt tiếp theo.')
                elif (base/'queue9.started').exists():st.caption('Đợt 9 · Đã xếp lịch thêm 60 phút sau khi kiểm tra xong đợt 8.')
                continue
            seconds=0
            target=3950 if part==9 else 3600
            rows=[]
            states=[]
            last=0
            verified=0
            for d,folder,quota in [('D2','ft_plus',490 if part==9 else 420),('D1','ft_base',300)]:
                dest=root/folder/d
                scores={}
                if (dest/'verified.json').is_file():
                    with (dest/'results.csv').open(encoding='utf-8-sig',newline='') as f:
                        scores={x['model']:x for x in csv.DictReader(f)}
                    verified+=1
                for k,title in MODELS.items():
                    file=dest/(k+'.json')
                    s=load(file)
                    if s:last=max(last,file.stat().st_mtime)
                    t=s.get('seconds',0)
                    seconds+=min(t,quota)
                    if 0<t<quota:states.append(d+' · '+title)
                    r=scores.get(k)
                    fmt=lambda key: (str(r[key])+'/'+str(r[key+'_n'])+' · '+format(int(r[key])*100/int(r[key+'_n']),'.2f')+'%') if r else 'Chờ kiểm tra'
                    rows.append({'Bộ':d,'Mô hình':title+(' ★' if r and r['selected']=='1' else ''),'Phút đã chạy':round(t/60,2),'Trạng thái':'Đã kiểm tra' if r else ('Chờ đánh giá' if t>=quota else ('Đang chạy' if t and time.time()-file.stat().st_mtime<150 else ('Chưa cập nhật' if t else 'Đang chờ'))),'Test nội bộ':fmt('test'),'Ảnh mới':fmt('fresh')})
            label='Hoàn tất' if verified==2 else ('Chưa có cập nhật mới' if last and time.time()-last>150 else (' · '.join(states) or 'Đang chuẩn bị hoặc kiểm tra'))
            st.progress(min(1.,seconds/target),text=f'Đợt {part}  ·  {label}  ·  {seconds/60:.1f} / {target/60:.1f} phút')
            with st.expander(f'Xem 10 mô hình và kết quả đợt {part}',expanded=False):
                st.dataframe(rows,hide_index=True,width='stretch')
                st.caption('★ Mô hình được chọn bằng tập validation. Điểm ảnh mới tính theo chú thích nguồn. Mẫu nhỏ chưa đại diện cho mọi ảnh thực tế.')
        st.caption('Đợt 9 có thêm thời gian chạy bù sau lần gián đoạn ghi tệp.')
        st.caption('Cập nhật mỗi 10 giây · Chỉ tính thời gian huấn luyện · D2 trước, D1 sau. Bản thử nghiệm chưa thay thế mô hình dự đoán của web.')
        if not (base/'web_opened.txt').exists():
            (base/'web_opened.txt').write_text(time.ctime())

