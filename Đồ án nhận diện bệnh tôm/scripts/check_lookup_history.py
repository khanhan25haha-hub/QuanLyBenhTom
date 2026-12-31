"""Check automatic case persistence and metadata completion in an isolated D folder."""
import sys,tempfile,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from shrimp_ml.casebook import save_case,list_cases,update_observation,update_review
from shrimp_ml.demo_features import assess_image_quality
from shrimp_ml.paths import ROOT

def main():
 with tempfile.TemporaryDirectory(dir=ROOT/'work/tmp') as t:
  folder=Path(t);cp=folder/'fake_checkpoint.pt';cp.write_bytes(b'test metadata only');root=folder/'casebook'
  im=Image.new('RGB',(300,240),'gray');result={'prediction':'Healthy','confidence':0.75,'probabilities':[('Healthy',.75),('WSSV',.25)]}
  args=dict(image=im,overlay=im,image_name='test.jpg',image_sha256=hashlib.sha256(b'image').hexdigest(),result=result,dataset_name='test',dataset_source_url='',model_id='test',model_name='test',revision='original',checkpoint_path=cp,image_quality=assess_image_quality(im),pond_code='Chưa nhập',sample_code='TC-001',species_recorded='Chưa xác định',root=root,lookup_id='test_lookup',save_mode='automatic')
  records=[save_case(dataset_id=ds,**args) for ds in ['D1','D2','D3']]
  assert len(list_cases(root))==3
  assert {r['lookup_id'] for r in list_cases(root)}=={'test_lookup'}
  record=update_observation(records[0]['case_id'],pond_code='A01',sample_code='M01',species_recorded='Tôm sú',observation_note='Quan sát mang',root=root)
  assert record['case_id']==records[0]['case_id'] and len(list_cases(root))==3
  assert 'A01' in (root/record['case_id']/'report.html').read_text(encoding='utf8')
  assert (root/record['case_id']/'original.jpg').exists()
  update_review(record['case_id'],'Đề nghị xét nghiệm','Cần đối chiếu',root=root)
  assert len(list_cases(root)[0]['review_history']) + sum(len(r['review_history']) for r in list_cases(root)[1:])==1
  for invalid in ['', 'x'*61]:
   try:update_observation(record['case_id'],pond_code=invalid,sample_code='M01',species_recorded='',observation_note='',root=root)
   except ValueError:pass
   else:raise AssertionError('invalid pond accepted')
  assert len(list_cases(root))==3
 print('PASS: 3 grouped automatic records, metadata updates without duplicates, images/HTML and review history, input validation; isolated on D')
if __name__=='__main__':main()
