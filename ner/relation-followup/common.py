"""Run provenance and resource sampling without GPU or external inference services."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import threading
import time
import psutil

ROOT=Path(__file__).resolve().parent

def digest(value):return hashlib.sha256(value).hexdigest()
def save(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n');temp.replace(path)
def guard():
    if psutil.virtual_memory().available<8*1024**3:raise RuntimeError('Available memory below 8 GiB')
def provenance(script):
    packages={}
    for name in ['torch','transformers','tokenizers','huggingface-hub','splink','duckdb','psutil','pyarrow']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    return {'script':Path(script).name,'codeSha256':digest(Path(script).read_bytes()),'platform':platform.platform(),
            'packages':packages,'startedAt':time.time(),'device':'cpu','threads':4}

class Monitor:
    def __init__(self):
        self.stop=threading.Event();self.peak=0;self.minimum=2**63;self.thread=threading.Thread(target=self.run,daemon=True)
    def run(self):
        process=psutil.Process()
        while not self.stop.is_set():
            self.peak=max(self.peak,process.memory_info().rss);self.minimum=min(self.minimum,psutil.virtual_memory().available)
            self.stop.wait(.05)
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join()
    def result(self):return {'sampledPeakRssBytes':self.peak,'minimumSystemAvailableBytes':self.minimum,'samplingIntervalSeconds':.05}
