from pathlib import Path as P
import sys, csv, json, hashlib, collections
import numpy as np
from PIL import Image, ImageOps
from shrimp_ml.advanced11 import torch, netfor, F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ROOT=P('experiments/doi_chieu_ai_01')
IDS={'tiger_shrimp_bd':'D1','whiteleg_external':'D2','shrimp_web_curated':'D3'}
def prep(im):
    return np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((224,224),Image.Resampling.BICUBIC))
@torch.inference_mode()
def encode(net,imgs):
    x=torch.from_numpy(np.stack(imgs)).to(next(net.parameters()).device).permute(0,3,1,2).float()/255
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',enabled=x.is_cuda):
        out=net.forward_features(torch.cat([x,x.flip(3)]))
    f=torch.cat([out['x_norm_clstoken'],out['x_norm_patchtokens'].mean(1)],1)
    return F.normalize(sum(f.float().chunk(2))).cpu().numpy()
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rows(ds):
    if ds!='D3':
        return [r for r in read(P('experiments/dot_16')/ds/'manifest.csv') if r['split'] in ('train','val','test')]
    return [dict(path=str(p),label=p.parent.name,split=p.parents[1].name,group=p.stem,sha=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(P('experiments/kiem_soat_ro_ri_3x5_v2/data/D3').glob('*/*/*')) if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp')]
def linear(x,y,c):
    if len(set(y))==1:return np.zeros((x.shape[1]+1,1))
    m=LogisticRegression(C=c,max_iter=800).fit(x,y)
    w=np.column_stack((m.coef_,m.intercept_)).T
    return np.column_stack((np.zeros(len(w)),w)) if w.shape[1]==1 else w
def classifier_scores(bank,x):
    def score(w):
        z=x@w[:-1]+w[-1]
        z=np.exp(z-z.max(1,keepdims=True))
        return z/z.sum(1,keepdims=True)
    a=score(bank['gate'])
    prob=np.column_stack([a[:,0],a[:,1:]*score(bank['sub'])])
    return prob

def infer(bank,x):
    prob=classifier_scores(bank,x)
    sim=x@bank['x'].T
    rank=np.argsort(-sim,axis=1)[:,:7]
    votes=np.eye(prob.shape[1])[bank['y'][rank]].mean(1)
    return (1-bank['alpha'])*prob+bank['alpha']*votes,rank
def train(ds,net):
    held=read(P('experiments/dot_22/Giu_ngoai_train_165.csv'))
    assert len(held)>=165
    blocked={r['sha'] for r in held}
    data=rows(ds)
    other=[r for r in data if r['split']!='train']
    forbidden=blocked|{r['sha'] for r in other}
    groups={r['group'] for r in other}|{r['group'] for r in data if r['sha'] in forbidden}
    tr={}
    for r in data:
        if r['split']=='train' and r['group'] not in groups and r['sha'] not in forbidden:tr.setdefault(r['sha'],r)
    data=list(tr.values())+other
    for r in data:assert hashlib.sha256(P(r['path']).read_bytes()).hexdigest()==r['sha'],r['path']
    labels=sorted({r['label'] for r in data},key=lambda k:(k not in ['Healthy','D4_Healthy','No_White_Spot_Annotated'],k))
    print(ds,len(tr),len(other),labels,flush=True)
    x=np.concatenate([encode(net,[prep(Image.open(r['path'])) for r in data[i:i+16]]) for i in range(0,len(data),16)])
    y=np.array([labels.index(r['label']) for r in data])
    t,v,q=[np.array([r['split']==k for r in data]) for k in ('train','val','test')]
    assert set(y[t])==set(y)
    best=-1
    for c in [1,10,100,1000]:
        b=t&(y>0)
        bank=dict(x=x[t],y=y[t],gate=linear(x[t],(y[t]>0).astype(int),c),sub=linear(x[b],y[b]-1,c),labels=np.array(labels),paths=np.array([r['path'] for r in tr.values()]),groups=np.array([r['group'] for r in tr.values()]))
        for a in [0,.2,.5]:
            bank['alpha']=a
            f=f1_score(y[v],infer(bank,x[v])[0].argmax(1),average='macro')
            if f>best:best=f;winner=bank.copy();reg=c
    p=infer(winner,x[q])[0].argmax(1)
    report=dict(dataset=ds,train=int(t.sum()),val=int(v.sum()),test=len(p),correct=int((p==y[q]).sum()),macro_f1=float(f1_score(y[q],p,average='macro')),val_f1=float(best),C=reg,alpha=winner['alpha'])
    print(report,flush=True)
    np.savez_compressed(ROOT/(ds+'.npz'),**winner)
    (ROOT/(ds+'.json')).write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model=netfor('dinov2_linear_probe')
    print(next(model.parameters()).device)
    with threadpool_limits(3):
        for ds in IDS.values():
            if not (ROOT/(ds+'.npz')).exists():train(ds,model)
