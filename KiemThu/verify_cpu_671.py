"""CPU reproducibility check. Reads original CSVs, writes only beside this script."""
import sys, os
from pathlib import Path
where=Path(__file__).resolve().parent
root=where.parent/'Đồ án nhận diện bệnh tôm'
os.chdir(root)
sys.path.insert(0,str(root))
import cv2
cv2.setNumThreads(1)
import json
results=[]
import torch,pathlib,json,pandas as pd
from pathlib import Path as P,PureWindowsPath
from PIL import Image
from shrimp_ml.inference import load_checkpoint
from shrimp_ml.study_protocol import get_protocol
torch.set_num_threads(2)
plan=get_protocol()
for c in plan['configurations']:
 if c['model_id']!='efficientnet_b0':continue
 ds=c['dataset_id'];path=P(c['checkpoint']);df=pd.read_csv(path.parent/'test_predictions.csv')
 net,ck,tr=load_checkpoint(path,torch.device('cpu'))
 def img(p):return tr(Image.open(P(plan['data_dirs'][ds])/P(*PureWindowsPath(p).parts[-3:])).convert('RGB'))


 ref=torch.tensor(df[['probability_'+l for l in ck['class_names']]].values)
 bs=ck['batch_size']
 with torch.no_grad():
  scores=[]
  for i in range(0,len(df),bs):
   x=torch.stack([img(p) for p in df.path[i:i+bs]])
   scores.append(net(x).div(max(ck.get('temperature',1),1)).softmax(1))
 y=torch.cat(scores)
 err=(y-ref).abs().amax(1)
 pred=[ck['class_names'][i] for i in y.argmax(1).tolist()]
 entry=dict(dataset=ds,n=len(df),batch_size=bs,within=int((err<.001).sum()),max_abs=err.max().item(),same_label=int((df.predicted_label==pred).sum()),correct=int((df.true_label==pred).sum()))
 print(entry,flush=True)
 results.append(entry)
(where/'CPU_671.json').write_text(json.dumps(results,indent=2),'utf8')
if sum(t['n'] for t in results)!=671 or any(t['within']!=t['n'] or t['same_label']!=t['n'] for t in results):raise SystemExit(1)
