from pathlib import Path as P
import sys,os,json,csv,hashlib,collections
d=P("experiments/nang_cao_3x5_v10");v=d.with_name('nang_cao_3x5_v11')
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def h(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
if __name__=='__main__':sys.path.insert(0,str(P.cwd()))
from shrimp_ml import runtime
import numpy as np,torch,torchvision.models as m,torch.nn as nn,torch.nn.functional as F,joblib,gc,time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,log_loss
from sklearn.preprocessing import normalize
from PIL import Image,ImageOps
from threadpoolctl import threadpool_limits
if __name__=='__main__':threadpool_limits(4);torch.set_num_threads(4)
cache=P(__file__).resolve().parents[1]/'work/torch_cache/hub'
torch.hub.set_dir(str(cache.resolve()))
def netfor(k):
 if k.startswith('dino'):
  net=torch.hub.load(str(cache/'facebookresearch_dinov2_main'),'dinov2_vits14',source='local',pretrained=False)
  net.load_state_dict(torch.load(cache/'checkpoints/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True))
 else:
  net=getattr(m,k)(weights='DEFAULT')
  if k=='resnet18':net.fc=nn.Identity()
  elif k=='vgg16_bn':net=nn.Sequential(net.features,nn.AdaptiveAvgPool2d(1),nn.Flatten())
  else:net.classifier=nn.Identity()
 return net.eval().to('cuda' if torch.cuda.is_available() else 'cpu')

models=['dinov2_linear_probe','efficientnet_b0','resnet18','densenet121','vgg16_bn']
@torch.inference_mode()
def features(k,net,rows):
 blocks=[]
 for i in range(0,len(rows),8):
  x=torch.from_numpy(np.stack([np.array(frame(r))for r in rows[i:i+8]])).to(next(net.parameters()).device).permute(0,3,1,2).float()/255
  x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  views=[]
  for z in [F.interpolate(x,(224,224),mode='bilinear',antialias=True),x]:
   with torch.autocast('cuda',enabled=next(net.parameters()).is_cuda):
    a=torch.cat([z,z.flip(3)])
    if k.startswith('dino'):
     y=net.forward_features(a);b=torch.cat([y['x_norm_clstoken'],y['x_norm_patchtokens'].mean(1)],1)
    else:b=net(a)
   views.append(torch.stack(b.float().chunk(2)).mean(0).cpu().numpy())
  blocks.append(np.stack(views,axis=1))
 return np.concatenate(blocks)
def transform(x,j):
 a=normalize(x[:,0]);b=normalize(x[:,1])
 return normalize([a,b,np.hstack([a,b])][j])

def frame(r):
 if 'image' in r:im=r['image'].convert('RGB')
 else:im=ImageOps.exif_transpose(Image.open(r.get('clean_path') or r['path'])).convert('RGB')
 im=im.resize((336,336))
 if r.get('masked'):
  mask=Image.open(r['mask']).convert('L').resize(im.size)
  im=Image.blend(im,Image.composite(im,Image.new('RGB',im.size,(120,120,120)),mask),.65)
 return im
def run(ds):
 root=P('models/nang_cao_11')/ds
 R=read(root/'manifest.csv')
 T,V,E=[[x for x in R if x['split']==s]for s in ['train','val','test']]
 masks=[dict(x,masked=True)for x in T if x['mask']]
 groups=collections.Counter(x['group']for x in T)
 W=np.array([(.30 if x.get('masked') else .70 if x['mask']else 1.)/np.sqrt(groups[x['group']])for x in T+masks]);W*=len(T)/W.sum()
 N=[x for x in read(v/'demo_test.csv')if x['dataset']==ds]
 H=read(d.with_name('nang_cao_3x5_v8')/'Giu_ngoai_train_151.csv')
 names=sorted(set(r['label']for r in T))
 assert not {x['sha']for x in T}&{x['sha']for x in V+E+N+H}
 Q=[r for r in H[:125]if r['label']in names]if ds=='D2' else [r for r in H[142:] if r['label']in names]
 def labels(rows):return np.array([names.index(x['label'])for x in rows])
 y=labels(T+masks);yv=labels(V)
 stats=[]
 for k in models:
  net=netfor(k)
  x=features(k,net,T+masks+V)
  best=(-1,-1e6)
  for j in range(3):
   z=transform(x,j)
   for balance in [None,'balanced']:
    for c in [1,10,100]:
     clf=LogisticRegression(C=c,class_weight=balance,max_iter=1000,random_state=42).fit(z[:len(y)],y,sample_weight=W)
     p=clf.predict_proba(z[len(y):]);s=(float(f1_score(yv,p.argmax(1),average='macro')),-float(log_loss(yv,p)))
     if s>best:
      best=s;obj=dict(clf=clf,view=j,classes=names,model=k,manifest=h(root/'manifest.csv'),validation=s)
  joblib.dump(obj,root/(k+'.joblib'))
  stats.append(dict(model=k,f1=best[0],loss=-best[1],sha=h(root/(k+'.joblib'))))
  print(ds,k,best,flush=True)
  del net;gc.collect();torch.cuda.empty_cache()
 win=max(stats,key=lambda x:(x['f1'],-x['loss']))['model']
 (root/'lock.json').write_text(json.dumps(dict(winner=win,models=stats,train=len(T),mask=len(masks)),indent=2))
 results=[]
 for k in models:
  net=netfor(k);obj=joblib.load(root/(k+'.joblib'))
  p=obj['clf'].predict_proba(transform(features(k,net,E+N+Q),obj['view']))
  pred=p.argmax(1);assert len(p)==len(E+N+Q)
  np.savez_compressed(root/(k+'.npz'),scores=p,labels=labels(E+N+Q),sha=[x['sha']for x in E+N+Q],names=names)
  res=dict(model=k,selected=int(k==win),test=int(sum(pred[:len(E)]==labels(E))),test_n=len(E),new=int(sum(pred[len(E):len(E)+len(N)]==labels(N))),new_n=len(N),previous=int(sum(pred[-len(Q):]==labels(Q))),previous_n=len(Q))
  results.append(res);print(res,flush=True)
  del net;gc.collect();torch.cuda.empty_cache()
 with open(root/'results.csv','w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
if __name__=='__main__':
 for ds in ['D2','D1']:
  if not P('models/nang_cao_11',ds,'results.csv').exists():run(ds)

