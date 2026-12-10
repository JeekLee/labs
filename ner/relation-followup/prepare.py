import json,os,time
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import snapshot_download
models={'ainize/klue-bert-base-re':'2f2020505553ad3d31c3e3131bc2d517692e03c0','Babelscape/mrebel-large':'50e0587ac7ac87d28b9abd069d72333528a5aa09'}
for name,rev in models.items():
 t=time.perf_counter();print('Downloading',name,flush=True)
 p=snapshot_download(name,revision=rev,allow_patterns=['*.json','*.txt','*.model','*.bpe','model.safetensors','README.md']+(['pytorch_model.bin'] if name.startswith('ainize/') else []))
 info={'model':name,'revision':rev,'path':p,'prepareSeconds':time.perf_counter()-t}
 Path('results/'+name.split('/')[0]+'-prepare.json').write_text(json.dumps(info,indent=2)+'\n');print(info,flush=True)
