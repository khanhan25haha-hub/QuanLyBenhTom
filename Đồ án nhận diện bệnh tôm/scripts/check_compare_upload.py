"""Exercise the actual comparison UI block without loading ML checkpoints."""
import ast,io,hashlib,tempfile,sys
from pathlib import Path
from contextlib import nullcontext
from collections import Counter
from types import SimpleNamespace
from PIL import Image,UnidentifiedImageError
import pandas as pd
R=Path(__file__).resolve().parents[1]
source=ast.parse((R/'app.py').read_text(encoding='utf8'))
node=next(n for n in ast.walk(source) if isinstance(n,ast.With) and isinstance(n.items[0].context_expr,ast.Name) and n.items[0].context_expr.id=='compare_tab')
table=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='comparison_score_table')
code=compile(ast.Module(body=[table,*node.body],type_ignores=[]),str(R/'app.py'),'exec')
class UI:
 def __init__(self,upload):self.upload=upload;self.session_state={};self.errors=[]
 def file_uploader(self,*a,**k):return self.upload
 def selectbox(self,*a,**k):return 'D'
 def spinner(self,*a,**k):return nullcontext()
 def button(self,label,**k):return label=='Chạy so sánh 5 mô hình'
 def columns(self,count,**kw):return [self]*(count if isinstance(count,int) else len(count))
 def error(self,msg):self.errors.append(msg)
 def __getattr__(self,k):return lambda *a,**kw:None

def png(color):
 b=io.BytesIO();Image.new('RGB',(200,200),color).save(b,format='PNG');return b.getvalue()
with tempfile.TemporaryDirectory(dir=R/'work/tmp') as tmp:
 p=Path(tmp)/'model.pt';p.write_bytes(b'test stub')
 names=['a','b','c','d','e'];calls=[]
 def predict(im,*args):
  calls.append(im.getpixel((0,0)));return dict(prediction='Healthy',confidence=.7,probabilities=[('Healthy',.7),('WSSV',.3)])
 def run(ui,image=None,raw=None):
  scope=dict(scope="D",reference_checks=[],st=ui,image=image,raw=raw,ai_mode=False,EXTERNAL_DATASET='whiteleg_external',Image=Image,UnidentifiedImageError=UnidentifiedImageError,
   read_image=lambda b:Image.open(io.BytesIO(b)).convert('RGB'),available_ids=['D'],DATASETS={'D':{'title':'D','classes':'Khỏe, đốm trắng'}},
   ANALYSIS_OPTIONS={'D':('D',('D',))},STUDY_MODEL_IDS=names,PROBE_ID='dinov2_linear_probe',MODEL_NAMES={x:x for x in names},model_file=lambda *a:p,revision='original',REPORT_ROOT=Path(tmp),
   hashlib=hashlib,torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),device=lambda x:x),
   inference_lock=nullcontext,cached_predictor=lambda *a:None,predict_loaded=predict,
   test_accuracy=lambda *a:.6,label_name=lambda x:x,Counter=Counter,pd=pd)
  exec(code,scope);return scope
 ui=UI(SimpleNamespace(getvalue=lambda:png('red')));scope=run(ui)
 assert not ui.errors and calls==[(255,0,0)]*5
 assert len(ui.session_state['comparison_result'][1])==5
 summary=scope['summary']
 assert summary['Bệnh / trạng thái'].tolist()==['Healthy','WSSV']
 assert summary['Điểm trung bình (%)'].tolist()==[70,30]
 assert summary['Số mô hình xếp đầu'].tolist()==[5,0]
 incomplete=scope['comparison_score_table']({'a':{'Healthy':.7,'WSSV':.3},'b':{'Healthy':.8}},Counter(Healthy=2))
 assert pd.isna(incomplete.loc[incomplete['Bệnh / trạng thái']=='WSSV','Điểm trung bình (%)'].item())
 calls.clear();run(ui,Image.new('RGB',(50,50),'blue'),png('blue'))
 assert calls==[(255,0,0)]*5 # independent upload takes priority
 calls.clear();run(UI(SimpleNamespace(getvalue=lambda:b'bad')))
 assert not calls
 calls.clear();run(UI(None),Image.new('RGB',(50,50),'blue'),png('blue'))
 assert calls==[(0,0,255)]*5
 print('PASS: five model predictions, complete label scores and missing-label guard, upload priority, invalid image guard and main-image fallback; inference stubbed')
