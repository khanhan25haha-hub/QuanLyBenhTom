"""Validate source coverage, image integrity and render all reference cards without ML."""
import sys,json,hashlib,types
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from shrimp_ml.reference_catalog import *
from shrimp_ml.whiteleg_catalog import WHITELEG_DISEASES
from shrimp_ml.disease_knowledge import TOPICS, TOPIC_CODES, matches_record
from shrimp_ml.disease_visuals import render_visual_guide
assert set(WHITELEG_IMAGE_SOURCES)<={x['code'] for x in WHITELEG_DISEASES}
assert {r['code'] for r in WHITELEG_DISEASES}==set('WSSV RED_BODY TSV IMNV AHPND EHP IHHNV YHV1 DIV1 NHP VIBRIO WFS BMN BG RMS TPD VCMD FUS'.split())
assert {r['code'] for r in TIGER_DISEASES}==set('WSSV BG YHV1 Healthy RED_BODY AHPND EHP MBV HPV IHHNV BMN VIBRIO WFS FOULING SOFT EROSION LUM FUS'.split())
assert {'MBV','HPV','FOULING'} <= {x['code'] for x in TIGER_DISEASES}
assert {'TSV','IMNV','NHP','RMS'} <= {x['code'] for x in WHITELEG_DISEASES}
assert not {'IMNV','NHP','RMS'} & {x['code'] for x in TIGER_DISEASES}
for catalog in [WHITELEG_DISEASES,TIGER_DISEASES]:
 for row in catalog:
  assert row['url'].startswith('https://') and row['source'] and row['watch']
for x in load_image_manifest():
 assert x['use_for_training'] is False
 p=LIBRARY/x['file'];Image.open(p).verify()
 assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
for x in TIGER_DISEASES:
 if x.get('label'):
  assert any((ROOT/'data/processed/tiger_shrimp_bd/test'/x['label']).glob('*.jpg'))
 else:
  assert x['code'] in {'RED_BODY','AHPND','EHP','MBV','HPV','IHHNV','BMN','VIBRIO','WFS','FOULING','SOFT','EROSION','LUM','FUS'}
for catalog, expected_liver in [(WHITELEG_DISEASES, {'AHPND','EHP','NHP','BMN','TPD'}),(TIGER_DISEASES, {'AHPND','EHP','MBV','HPV','BMN'})]:
 assert len({x['code'] for x in catalog})==len(catalog)
 for topic,expected in [('Đốm trắng',{'WSSV'}),('Đỏ thân',{'RED_BODY'}),('Gan tụy',expected_liver)]:
  assert {x['code'] for x in catalog if matches_record(x,topic=topic)}==expected
 for query in ['gan tụy','GAN TUY','gan tị','gan tuỵ']:
  assert {x['code'] for x in catalog if matches_record(x,query)}==expected_liver
 assert {x['code'] for x in catalog if matches_record(x,'do than')}=={'RED_BODY'}
 assert {x['code'] for x in catalog if matches_record(x,'đóm trắng')}=={'WSSV'}
 assert not [x for x in catalog if matches_record(x,'no_matching_disease')]
 assert {x['code'] for x in catalog if matches_record(x,group='Virus',topic='Gan tụy')}=={'BMN'} | ({'MBV','HPV'} if catalog is TIGER_DISEASES else set())
 for topic in TOPICS[1:]:
  assert {x['code'] for x in catalog if matches_record(x,topic=topic)}=={x['code'] for x in catalog} & TOPIC_CODES[topic]
rows=json.loads((LIBRARY/'github_sources.json').read_text(encoding='utf8'));assert len(rows)==4
assert all(len(x['commit'])==40 for x in rows)
# Render smoke: exercise every branch of reference-only UI, no model inference.
class UI:
 def __init__(self):self.images=0;self.topic='Tất cả'
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def columns(self,spec,**kw):return [self]* (spec if isinstance(spec,int) else len(spec))
 def container(self,**kw):return self
 def expander(self,*a,**kw):return self
 def text_input(self,*a,**kw):return ''
 def selectbox(self,*a,**kw):return 'Tất cả'
 def radio(self,*a,**kw):return self.topic
 def image(self,p,*a,**kw):
  for f in p if isinstance(p,list) else [p]:assert Path(f).is_file();Image.open(f).verify();self.images+=1
 def __getattr__(self,name):return lambda *a,**k:None
ui=UI();sys.modules['streamlit']=ui
render_tiger_catalog();render_github_sources()
# Exercise actual whiteleg page body and each topic in both pages, without ML imports.
import ast
tree=ast.parse((ROOT/'app.py').read_text(encoding='utf8'))
node=next(n for n in ast.walk(tree) if isinstance(n,ast.With) and isinstance(n.items[0].context_expr,ast.Name) and n.items[0].context_expr.id=='disease_tab')
code=compile(ast.Module(body=node.body,type_ignores=[]),str(ROOT/'app.py'),'exec')
from shrimp_ml.prediction_catalog import trained_rows, TRAINED_NAMES
for cat,key,expected in [(WHITELEG_DISEASES,'whiteleg_external',{'WSSV','TSV','IMNV'}),(TIGER_DISEASES,'tiger_shrimp_bd',{'WSSV','BG','YHV1'})]:
 assert {r['code'] for r in trained_rows(cat,key)}==expected
 for choice in [None,*sorted(expected)]:
  ui.topic=TRAINED_NAMES[choice] if choice else 'Tất cả'
  shown=[]
  ui.markdown=lambda line,*a,**kw:shown.append(line)
  if key=='tiger_shrimp_bd':render_tiger_catalog()
  else:exec(code,dict(st=ui,WHITELEG_DISEASES=cat,EXTERNAL_DATASET=key,matches_record=matches_record,render_disease_details=render_disease_details,render_visual_guide=render_visual_guide,render_source_evidence=render_source_evidence))
  assert {line.split(' · ')[-1] for line in shown if line.startswith('#### ') and ' · ' in line}==({choice} if choice else expected),shown[:2]
assert ui.images>0
print(f'PASS: {len(WHITELEG_DISEASES)} whiteleg cards, {len(TIGER_DISEASES)} tiger cards, 8 topic rules, 3 trained diseases per species in UI, accent/spelling aliases, model/reference separation, 4 pinned GitHub sources, {ui.images} image render calls; SHA-256/image decoding verified; UI simulated, no inference')
