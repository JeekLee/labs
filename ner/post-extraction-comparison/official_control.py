"""Probe GLiREL's documented English example and retain unthresholded relation scores."""
import json
import os
from pathlib import Path
import re
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from run import load_pipeline

torch.set_num_threads(4)
path=Path(__file__).with_name('results')/'glirel-official-control.json'
if path.exists():raise SystemExit('Refusing to overwrite control result')
meta={};predict=load_pipeline(meta);model=predict.relation_model
text='Derren Nesbitt had a history of being cast in "Doctor Who", having played villainous warlord Tegana in the 1964 First Doctor serial "Marco Polo".'
pieces=list(re.finditer(r'\w+|[^\w\s]',text));tokens=[m.group() for m in pieces]
ner=[]
for surface in ['Marco Polo','First Doctor']:
    start=text.index(surface);end=start+len(surface)
    indices=[i for i,m in enumerate(pieces) if start<=m.start() and m.end()<=end]
    ner.append([indices[0],indices[-1],'PERSON',surface])
labels=['country of origin','licensed to broadcast to','father','followed by','characters']
with torch.inference_mode():raw=model.predict_relations(tokens,labels,ner=ner,threshold=0.0,top_k=-1)
payload=dict(note='Official README text/labels; regex punctuation tokenizer approximates its spaCy tokens. Threshold 0 returns scores; no tuning of Korean evaluation.',meta=meta,text=text,tokens=tokens,ner=ner,labels=labels,raw=raw)
path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(raw,indent=2))
