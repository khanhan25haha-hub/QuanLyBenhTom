from .advanced11 import netfor, read, torch, np, Image, ImageOps, P, json, h
import cv2
ROOT=P(__file__).resolve().parents[1]
DEST=ROOT/'models/nang_cao_11'
N=28
SIDE=N*14

@torch.inference_mode()
def patches(net,imgs):
    x=np.stack([np.array(im.convert('RGB').resize((SIDE,SIDE))) for im in imgs])
    a=torch.from_numpy(x).to(next(net.parameters()).device).permute(0,3,1,2).float()/255
    a=(a-a.new_tensor([.485,.456,.406])[None,:,None,None])/a.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',enabled=a.is_cuda):
        z=net.forward_features(a)['x_norm_patchtokens']
    return z.float().cpu().numpy().reshape(len(imgs),N,N,-1)

def mask_patch(x,w,b):
    return (x@w+b)>0

def lab(im):
    a=np.array(im.convert('RGB').resize((SIDE,SIDE)))
    return cv2.resize(cv2.cvtColor(a,cv2.COLOR_RGB2LAB).astype('float32'),(N,N),interpolation=cv2.INTER_AREA)

def distances(x,colors,bank,ref):
    # Estimate local colour deviation against visually similar patches.
    z=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
    sim=z@bank.T
    near=np.argpartition(-sim,16,axis=1)[:,:16]
    c=ref[near]
    delta=colors-np.median(c,axis=1)
    return np.linalg.norm(delta/[40,10,10],axis=1),delta

def center(c):
    return c-np.median(c,axis=0)

def train():
    import zipfile,hashlib,io
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
    torch.set_num_threads(4)
    net=netfor('dinov2_linear_probe')
    audit=ROOT/'experiments/nang_cao_3x5_v11'
    excluded={r['sha'] for r in read(audit.parent/'nang_cao_3x5_v8/Giu_ngoai_train_151.csv')+read(audit/'demo_test.csv')}
    for ds in ['D1','D2']:
        excluded.update(r['sha'] for r in read(DEST/ds/'manifest.csv'))
    z=zipfile.ZipFile(next((ROOT/'data/raw/lesion_mask_candidates').glob('kaggle*zip')))
    seen=set()
    log={'source':z.read('data.yaml').decode(),'archive_sha':h(z.filename),'files':{}}
    for split in ():
        files=[]
        for path in sorted(z.namelist()):
            if not path.startswith(split+'/images/') or not path.endswith('.jpg'):continue
            stem=P(path).name.split('.rf.')[0]
            sha=hashlib.sha256(z.read(path)).hexdigest()
            if stem in seen or sha in seen or sha in excluded:continue
            seen.update((stem,sha))
            files.append(path)
        print(split,len(files),flush=True)
        log['files'][split]=files
        features=[];labels=[]
        for start in range(0,len(files),6):
            imgs=[]
            for path in files[start:start+6]:
                imgs.append(Image.open(io.BytesIO(z.read(path))).convert('RGB'))
                mask=np.zeros((SIDE,SIDE),np.uint8)
                for line in z.read(path.replace('/images/','/labels/')[:-3]+'txt').decode().splitlines():
                    points=np.array(line.split()[1:],float).reshape(-1,2)
                    if len(points)>=3:cv2.fillPoly(mask,[(points*SIDE).astype('int32')],1)
                labels.append(cv2.resize(mask.astype('float32'),(N,N),interpolation=cv2.INTER_AREA)>.5)
            features.extend(patches(net,imgs))
        X=np.array(features);Y=np.array(labels)
        if split=='train':
            clf=LogisticRegression(C=.01,max_iter=250,class_weight='balanced').fit(X.reshape(-1,X.shape[-1]),Y.ravel())
            w=clf.coef_[0].astype('float32');b=float(clf.intercept_[0])
        else:
            pred=mask_patch(X,w,b)
            log['patch_IoU']=float((pred&Y).sum()/(pred|Y).sum())
            print('IoU',log['patch_IoU'],flush=True)
    log=json.loads((audit/'region12.json').read_text()); old=np.load(DEST/'D1/visual12.npz');w=old['w'];b=float(old['b'])
    rng=np.random.default_rng(42)
    for ds in ('D2','D1'):
        train=[r for r in read(DEST/ds/'manifest.csv') if r['split']=='train' and r['label'].endswith('Healthy')]
        train=list({r['group']:r for r in train}.values())
        rng.shuffle(train)
        samples=[]
        for j in range(0,len(train),6):
            ims=[ImageOps.exif_transpose(Image.open(r['clean_path'] or r['path'])).convert('RGB') for r in train[j:j+6]]
            for im,x,r in zip(ims,patches(net,ims),train[j:j+6]):
                mask=mask_patch(x,w,b)
                if mask.sum()<20:continue
                idx=rng.choice(mask.sum(),size=min(48,mask.sum()),replace=False)
                samples.append((x[mask][idx],center(lab(im)[mask])[idx],r['sha']))
        assert len(samples)>=6
        n=max(2,len(samples)//4)
        bank,ref=[np.concatenate(t) for t in list(zip(*samples[n:]))[:2]]
        bank/=np.maximum(np.linalg.norm(bank,axis=1,keepdims=True),1e-6)
        score=np.concatenate([distances(x,c,bank,ref)[0] for x,c,_ in samples[:n]])
        threshold=float(np.quantile(score,.95))
        log[ds]=dict(bank=[s[2]for s in samples[n:]],calibration=[s[2]for s in samples[:n]],threshold=threshold)
        print(ds,len(samples)-n,n,threshold,flush=True)
        np.savez_compressed(DEST/ds/'visual13.npz',w=w,b=b,bank=bank,ref=ref,threshold=threshold,count=len(samples)-n)
    (audit/'region13.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':train()
