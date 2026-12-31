"""Review patch colour against same-species training controls and user examples."""
import streamlit as st
from .region13 import DEST, np, cv2, patches, lab, mask_patch, distances, center, Image, netfor

@st.cache_resource(max_entries=1,show_spinner=False)
def encoder():
    return netfor('dinov2_linear_probe')

def clean(m, minimum):
    n,ids,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
    return np.isin(ids,[i for i in range(1,n) if stats[i,4]>=minimum])

def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)

def compare(ds,x,c):
    root=DEST/ds
    with np.load(root/'visual13.npz') as a,np.load(root/'refs13.npz') as ref:
        def segment(f):
            return clean(mask_patch(f,a['w'],a['b']),10)
        m=segment(x)
        if m.sum()<20 or m.mean()>.94:
            return None
        z=x[m];cc=center(c[m])
        score,delta=distances(z,cc,a['bank'],a['ref'])
        diffs=[]
        for f,g in zip(ref['x'],ref['c']):
            rm=segment(f)
            if rm.sum()<20:continue
            sim=norm(z)@norm(f[rm]).T
            idx=np.argpartition(-sim,12,axis=1)[:,:12]
            diff=(cc[:,None,:]-center(g[rm])[idx])/[40,10,10]
            diffs.append(np.linalg.norm(diff,axis=2).min(axis=1))
        if not diffs:return None
        gap=np.min(diffs,axis=0)
        flags=m.copy()
        flags[m]=(score>float(a['threshold'])) & (gap>float(a['threshold'])*.65)
        flags=clean(flags,3)
        labmap=np.zeros_like(c)
        labmap[m]=delta
        return m,flags,labmap,int(a['count'])

def outline(im,m,flags):
    out=im.convert('RGB')
    out.thumbnail((900,650))
    rgb=np.array(out)
    for mask,color in [(m,(30,235,214)),(flags,(255,88,25))]:
        binary=cv2.resize(mask.astype('uint8'),out.size,interpolation=cv2.INTER_NEAREST)
        if mask is m:rgb[binary==0]=(rgb[binary==0]*.42).astype('uint8')
        else:rgb[binary>0]=rgb[binary>0]*.72+np.array(color)*.28
        lines=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(rgb,lines,-1,color,max(1,out.width//295))
    return Image.fromarray(rgb)

def describe(m,flags,delta):
    if not flags.any():return 'Chưa thấy cụm màu lệch rõ theo mẫu', ''
    n,ids,stats,centers=cv2.connectedComponentsWithStats(flags.astype('uint8'))
    i=1+stats[1:,4].argmax()
    x,y=centers[i]/len(m)
    pos=('trên','giữa','dưới')[int(y*3)]+' · '+('trái','trung tâm','phải')[int(x*3)]
    l,a,b=np.median(delta[ids==i],axis=0)
    axis=np.argmax(np.abs([l/40,a/10,b/10]))
    name=[('sáng hơn' if l>0 else 'tối hơn'),('đỏ hơn' if a>0 else 'thiên xanh lục'),('vàng hơn' if b>0 else 'thiên xanh lam')][axis]
    return 'Vùng màu cần kiểm tra · '+name, 'Cụm lớn nhất ở vùng '+pos+' của ảnh.'

@st.cache_data(max_entries=16,show_spinner=False)
def measure(ds,im):
    result=compare(ds,patches(encoder(),[im])[0],lab(im))
    if result is None:return None
    m,flags,delta,count=result
    title,position=describe(m,flags,delta)
    return outline(im,m,flags),title,position,flags.sum()/m.sum(),count

def render(ds,image):
    im=image.convert('RGB')
    im.thumbnail((1100,1100))
    if np.percentile(np.ptp(np.array(im.resize((128,128))),axis=2),98)<6:
        st.info('Ảnh gần như đen trắng. Không đủ thông tin để đối chiếu màu với mẫu khỏe.')
        return
    item=measure(ds,im)
    if item is None:
        st.info('Chưa tách rõ vùng tôm. Hãy chụp riêng một con trên nền trơn.')
        return
    preview,title,position,ratio,count=item
    species='tôm sú' if ds=='D1' else 'tôm thẻ'
    with st.container(border=True):
        st.markdown('#### '+title)
        a,b=st.columns([3,2])
        a.image(preview,caption='Xanh ngọc · vùng tôm ước tính  |  Cam · vùng khác màu',width='stretch')
        b.markdown('**Mẫu '+species+' bạn cung cấp**')
        for p in sorted((DEST/ds).glob('mau_*.png')):
            b.image(str(p),width='stretch')
        if position:a.write(position)
        if ratio:
            a.write(f'**{ratio:.1%}** diện tích vùng tôm ước tính có màu khác mẫu.')
            if ds=='D1' and 'vàng hơn' in title:
                a.write('Màu cam là lớp đánh dấu. Nếu vùng này nằm ở đầu, hãy chụp cận cảnh đầu và mang để kiểm tra.')
        st.caption(f'So với mẫu bạn gửi và {count} ảnh mang nhãn khỏe cùng bộ. Đã hiệu chỉnh độ sáng và sắc màu chung theo từng ảnh. Màu khác thường không xác nhận bệnh, màu giống mẫu cũng chưa loại trừ bệnh.')
        st.caption('Loài theo bộ bạn chọn. Kiểm tra đường viền vì mô hình có thể lấy nhầm tay, nền hoặc bỏ sót tôm. Không dùng tỷ lệ vùng màu làm điểm bệnh.')
