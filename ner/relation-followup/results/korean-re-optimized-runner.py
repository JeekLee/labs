"""CPU oracle-entity RE using a documented, already-finetuned Korean checkpoint."""
import json
import argparse
import math
import os
import random
import time
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from common import ROOT,Monitor,digest,guard,provenance,save
from probes import build,marked

MODEL='ainize/klue-bert-base-re';REV='2f2020505553ad3d31c3e3131bc2d517692e03c0'

def metrics(rows):
    rows=[r for r in rows if r.get('expectedLabel') is not None]
    tp=sum(r.get('prediction')==r['expectedLabel'] and r['expectedLabel']!='no_relation' for r in rows)
    fp=sum(r.get('prediction') not in [None,'no_relation'] and r.get('prediction')!=r['expectedLabel'] for r in rows)
    fn=sum(r['expectedLabel']!='no_relation' and r.get('prediction')!=r['expectedLabel'] for r in rows)
    p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0
    times=sorted(x['seconds'] for x in rows)
    return {'n':len(rows),'accuracy':sum(x.get('prediction')==x['expectedLabel'] for x in rows)/len(rows) if rows else None,
            'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,
            'p50Seconds':times[len(times)//2] if times else None,'p95Seconds':times[math.ceil(.95*len(times))-1] if times else None,
            'failures':sum('error' in x for x in rows)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dynamic-padding',action='store_true');parser.add_argument('--documents',action='store_true');args=parser.parse_args()
    suffix='-documents' if args.documents else '-dynamic' if args.dynamic_padding else ''
    target=ROOT/f'results/korean-re{suffix}.json'
    if target.exists():raise SystemExit('Refusing to overwrite results')
    meta=provenance(__file__);meta.update(model=MODEL,revision=REV,precision='FP32',batchSize=1,maximumTokens=128,
        padding='longest' if args.dynamic_padding else 'max_length')
    labels=json.loads((ROOT/'cache/relation_list.json').read_text())['relations']
    raw_path=ROOT/'cache/klue-re-v1.1_dev.json';data=json.loads(raw_path.read_text())
    meta['benchmarkSha256']=digest(raw_path.read_bytes());meta['probeSha256']=digest((ROOT/'probes.json').read_bytes())
    selected=random.Random(20261210).sample(range(len(data)),120)
    benchmark=[]
    for i in selected:
        r=data[i]
        def e(key):
            v=r[key];return {'text':v['word'],'start':v['start_idx'],'end':v['end_idx']+1}
        benchmark.append({'id':r['guid'],'sourceIndex':i,'text':r['sentence'],'subject':e('subject_entity'),'object':e('object_entity'),'expectedLabel':r['label']})
    with Monitor() as mon:
        guard();start=time.perf_counter()
        tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REV)
        model=AutoModelForSequenceClassification.from_pretrained(MODEL,revision=REV).cpu().eval()
        torch.set_num_threads(4)
        assert model.config.num_labels==len(labels)==30
        meta['loadSeconds']=time.perf_counter()-start;meta['parameterCount']=sum(p.numel() for p in model.parameters())
        def infer(row):
            text=marked(row)
            tokenized=tokenizer(text,max_length=128,truncation=True,padding=True if args.dynamic_padding else 'max_length',return_tensors='pt')
            with torch.inference_mode():probs=model(**tokenized).logits.softmax(-1)[0].tolist()
            top=sorted(range(len(probs)),key=lambda i:probs[i],reverse=True)
            return {'prediction':labels[top[0]],'confidence':probs[top[0]],'top3':[{'label':labels[i],'score':probs[i]} for i in top[:3]],
                    'truncated':len(tokenizer(text)['input_ids'])>128}
        # Warm-up is not part of measured sample latency.
        sample={'text':'손흥민은 대한민국에서 태어났다.','subject':{'text':'손흥민','start':0,'end':3},'object':{'text':'대한민국','start':5,'end':9}}
        meta['cardExample']=infer(sample)
        out={}
        groups=[('benchmark',benchmark),('probes',build())]
        if args.documents:
            from document_probes import build as document_cases
            groups=[('benchmark',[]),('probes',document_cases())]
            meta['documentProbeSourceSha256']=digest((ROOT/'document_probes.py').read_bytes())
        for group,rows in groups:
            out[group]=[]
            for row in rows:
                guard();t=time.perf_counter();record={k:v for k,v in row.items() if group=='probes' or k not in ['text','subject','object']}
                try:record.update(infer(row))
                except Exception as e:record['error']=repr(e)
                record['seconds']=time.perf_counter()-t;out[group].append(record)
                save(ROOT/f'results/korean-re{suffix}-{group}.partial.json',out[group])
                print(group,row['id'],record.get('prediction',record.get('error')),flush=True)
    meta.update(mon.result());meta['status']='complete'
    summary={'benchmark':metrics(out['benchmark']),
             'koreanProbes':metrics([r for r in out['probes'] if r['language']=='ko']),
             'englishProbes':metrics([r for r in out['probes'] if r['language']=='en'])}
    save(target,{'meta':meta,'labelOrder':labels,'summary':summary,**out});print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
