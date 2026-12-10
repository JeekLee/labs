"""English positive controls for interpreting an all-abstaining Korean RE run."""
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from run import load_pipeline,validate

torch.set_num_threads(4)
root=Path(__file__).resolve().parent
target=root/'results/pipeline-english-sanity.json'
if target.exists():raise SystemExit('Refusing to overwrite sanity results')
meta={};predict=load_pipeline(meta);out=[]
for text,values,predicate in [
    ('Alice sells a laptop.', [('Alice','PERSON'),('laptop','PRODUCT')], 'OFFERS'),
    ('Alice is affiliated with Acme.', [('Alice','PERSON'),('Acme','ORGANIZATION')], 'AFFILIATED_WITH'),
]:
    entities=[]
    for surface,typ in values:
        s=text.index(surface);entities.append(dict(type=typ,start=s,end=s+len(surface),text=surface))
    row=dict(text=text,entities=entities);start=time.perf_counter();pred,raw=predict(row);validate(text,pred)
    out.append(dict(text=text,referenceEntities=entities,expectedPredicate=predicate,prediction=pred,raw=raw,seconds=time.perf_counter()-start))
target.write_text(json.dumps(dict(note='Two English positive controls, not a benchmark; fixed threshold 0.5.',meta=meta,items=out),ensure_ascii=False,indent=2)+'\n')
print(json.dumps([dict(text=r['text'],prediction=r['prediction']) for r in out],indent=2))
