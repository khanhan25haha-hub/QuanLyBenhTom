"""Exercise the normal WebSocket/file-upload HTTP path using an isolated session."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shrimp_ml import runtime
import requests
from websockets.sync.client import connect
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
base='http://127.0.0.1:8501'
http=requests.Session();r=http.get(base+'/_stcore/health',timeout=10);r.raise_for_status()
token=http.cookies.get('_streamlit_xsrf','')
headers={'Cookie':'; '.join(f'{k}={v}' for k,v in http.cookies.items())}
with connect(base.replace('http:','ws:')+'/_stcore/stream',subprotocols=['streamlit',token or 'placeholder'],additional_headers=headers,origin=base,proxy=None,max_size=None,open_timeout=10) as ws:
 msg=BackMsg();msg.rerun_script.query_string='';ws.send(msg.SerializeToString())
 session=None;deadline=time.monotonic()+45
 while time.monotonic()<deadline:
  f=ForwardMsg.FromString(ws.recv(timeout=30))
  if f.HasField('new_session'):
   assert Path(f.new_session.main_script_path).resolve()==ROOT/'app.py',f.new_session.main_script_path
   session=f.new_session.initialize.session_id;break
 assert session,'No session initialized'
 msg=BackMsg();msg.file_urls_request.request_id='upload-diagnostic';msg.file_urls_request.session_id=session;msg.file_urls_request.file_names.append('kiem_tra_tai_anh.jpg');ws.send(msg.SerializeToString())
 response=None;deadline=time.monotonic()+45
 while time.monotonic()<deadline:
  f=ForwardMsg.FromString(ws.recv(timeout=30))
  if f.HasField('file_urls_response'):response=f.file_urls_response;break
 assert response is not None and not response.error_msg,str(response)
 file=response.file_urls[0]
 path=next((ROOT/'data/processed/tiger_shrimp_bd/test/Black Gill').glob('*.jpg'))
 url=file.upload_url
 if url.startswith('/'):url=base+url
 hdr={'X-Xsrftoken':token,'Origin':base}
 r=http.put(url,files={'file':('kiem_tra_tai_anh.jpg',path.read_bytes(),'image/jpeg')},headers=hdr,timeout=30)
 result={'upload_http_status':r.status_code,'upload_bytes':path.stat().st_size,'success':r.status_code in [200,204],'server_error':r.text[:300] if r.status_code>=400 else None,'test_session_only':True}
 (ROOT/'reports/kiem_tra_tai_anh_may_chu.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(result),flush=True)
 assert result['success'],result