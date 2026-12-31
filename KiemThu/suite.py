from pathlib import Path
import os,sys,subprocess,time,json,hashlib,csv,collections
W=Path(__file__).resolve().parent
R=W.parent/'Đồ án nhận diện bệnh tôm'
sys.path.insert(0,str(R))
os.chdir(R)
def js(p):return p.read_text('utf-8-sig')
def read(p):return json.loads(js(p))
def rows(p):return list(csv.DictReader(p.open(encoding="utf-8-sig",newline="")))
def wr(n,x):(W/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

assert __debug__, 'Assertions must be enabled'
if len(sys.argv)>1 and sys.argv[1]=='do':
 from unittest.mock import patch
 import runpy
 old=Path.write_text
 def write(p,*a,**kw):
  if p.suffix=='.json' and p.resolve().is_relative_to(R) and ('reports' in p.parts or 'experiments' in p.parts):
   p=W/('test_'+p.name)
  return old(p,*a,**kw)
 sys.argv=sys.argv[1:]
 with patch.object(Path,'write_text',write):runpy.run_path(str(R/'scripts/run_isolated_check.py'),run_name='__main__')
else:
 names=sys.argv[1:] or 'release_demo data sensitivity_training demo_features case_delete action_guidance lookup_history pixel_regions prediction_catalog reference_catalog reference_annotations reference_evidence batch_image_cards compare_upload direct_upload pixel_panel release_inference'.split()
 log=W/'suite.json';rec=read(log) if sys.argv[1:] and log.exists() else {}
 for name in names:
  t=time.monotonic()
  with (W/(name+'.log')).open('w',encoding='utf8') as stream:
   try:code=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'do','check_'+name+'.py'],timeout=360,stdout=stream,stderr=subprocess.STDOUT).returncode
   except subprocess.TimeoutExpired:code=124
  rec[name]=(code,round(time.monotonic()-t,1));wr('suite.json',rec);print(name,rec[name],flush=True)


 if any(rec[n][0] for n in names): raise SystemExit(1)
