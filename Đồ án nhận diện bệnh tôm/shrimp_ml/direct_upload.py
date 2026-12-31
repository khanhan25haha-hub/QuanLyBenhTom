"""Browser FileReader fallback for file-picker/upload-transport compatibility."""
import base64
import binascii
import io
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
MAX_BYTES=12*1024*1024
_component=components.declare_component('shrimp_direct_upload',path=str(Path(__file__).resolve().parents[1]/'assets/direct_upload'))

def decode_upload(payload):
    if payload is None:return None
    if not isinstance(payload,dict):raise ValueError('Dữ liệu tải ảnh chưa hợp lệ. Hãy chọn lại file.')
    name=payload.get('name','');encoded=payload.get('data','')
    if not isinstance(name,str) or not isinstance(encoded,str):raise ValueError('Thông tin file ảnh chưa hợp lệ.')
    if len(encoded)>(MAX_BYTES+2)//3*4:raise ValueError('Ảnh vượt 12 MB. Hãy chọn ảnh nhỏ hơn.')
    name=name.replace('\\','/').rsplit('/',1)[-1]
    if Path(name).suffix.lower() not in {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}:raise ValueError('Chưa hỗ trợ định dạng này. Chọn JPG, PNG, WEBP, BMP hoặc TIFF.')
    try:raw=base64.b64decode(encoded,validate=True)
    except (ValueError,binascii.Error) as error:raise ValueError('File ảnh truyền chưa đầy đủ. Hãy chọn lại file.') from error
    if not raw:raise ValueError('File ảnh rỗng. Hãy chọn ảnh khác.')
    if len(raw)>MAX_BYTES:raise ValueError('Ảnh vượt 12 MB. Hãy chọn ảnh nhỏ hơn.')
    if payload.get('size')!=len(raw):raise ValueError('Ảnh truyền chưa đầy đủ. Hãy chọn lại file.')
    upload=io.BytesIO(raw);upload.name=name;return upload

def direct_image_upload(*, key='direct_shrimp_image'):
    payload=_component(default=None,key=key)
    try:return decode_upload(payload)
    except ValueError as error:st.error(str(error));return None
