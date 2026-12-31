import torch,sys,os
print('cuda_available',torch.cuda.is_available(), 'cwd',os.getcwd(),flush=True)
assert not torch.cuda.is_available()
from streamlit.web.cli import main
sys.argv=['streamlit','run','app.py','--server.address=127.0.0.1','--server.port=8516','--server.headless=true','--browser.gatherUsageStats=false']
main()
