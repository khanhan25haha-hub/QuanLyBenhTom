"""Run project checks sequentially, isolating default casebook writes on D."""
from pathlib import Path
import sys,os,json,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
OUT=ROOT/'reports/kiem_thu_toan_bo_2026-11-29';OUT.mkdir(exist_ok=True)
names=sys.argv[1:] or [p.name for p in sorted((ROOT/'scripts').glob('check_*.py'))]
results=[]
suite_path=OUT/'suite_results.json'
previous={x['test']:x for x in json.loads(suite_path.read_text(encoding='utf8'))} if suite_path.exists() else {}
for name in names:
 start=time.monotonic();log=OUT/(name+'.log')
 command=[sys.executable,'-B','-u',str(ROOT/'scripts/run_isolated_check.py'),name]
 with log.open('w',encoding='utf8') as f:
  try:
   r=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=420,env=os.environ.copy());code=r.returncode
  except subprocess.TimeoutExpired:code=124
 item=dict(test=name,exit_code=code,passed=code==0,seconds=round(time.monotonic()-start,2),log=str(log.relative_to(ROOT)))
 results.append(item);(OUT/'latest_batch.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
 previous[name]=item;suite_path.write_text(json.dumps(list(previous.values()),ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(item,ensure_ascii=False),flush=True)
 if code:print(log.read_text(encoding='utf8')[-1600:],flush=True)
sys.exit(any(not x['passed'] for x in results))