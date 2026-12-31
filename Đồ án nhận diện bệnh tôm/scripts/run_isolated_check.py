from pathlib import Path
import sys,tempfile,runpy,inspect
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
import torch
torch.set_num_threads(4)
import shrimp_ml.casebook as cb
with tempfile.TemporaryDirectory(prefix='checks_',dir=ROOT/'work/tmp') as tmp:
 def wrapped(fn):
  def call(*a,**kw):
   if 'root' not in inspect.signature(fn).bind_partial(*a,**kw).arguments:kw['root']=Path(tmp)/'cases'
   return fn(*a,**kw)
  return call
 with patch.object(cb,'save_case',wrapped(cb.save_case)),patch.object(cb,'list_cases',wrapped(cb.list_cases)),patch.object(cb,'update_review',wrapped(cb.update_review)),patch.object(cb,'update_observation',wrapped(cb.update_observation)):
  filename=sys.argv[1];sys.argv=[filename];runpy.run_path(str(ROOT/'scripts'/filename),run_name='__main__')