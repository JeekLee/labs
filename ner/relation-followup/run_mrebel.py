"""Typed multilingual triplet generation with fixed, predeclared overlap mapping."""
import json
import argparse
import math
import os
import re
import time
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from common import ROOT,Monitor,digest,guard,provenance,save
from probes import build

MODEL='Babelscape/mrebel-large';REV='50e0587ac7ac87d28b9abd069d72333528a5aa09'
PREDICATES={'employer':'per:employee_of','headquarters location':'org:place_of_headquarters','residence':'per:place_of_residence'}

def parse(decoded):
    pattern=r'(?:<triplet>|<relation>)\s*([^<]+)<([^>]+)>\s*([^<]+)<([^>]+)>\s*([^<]+)'
    return [{'head':a.strip(),'headType':b.strip(),'tail':c.strip(),'tailType':d.strip(),'relation':e.strip()}
            for a,b,c,d,e in re.findall(pattern,decoded)]

def norm(s):return ' '.join(s.split()).casefold()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--documents',action='store_true');args=parser.parse_args()
    suffix='-documents' if args.documents else ''
    target=ROOT/f'results/mrebel{suffix}.json'
    if target.exists():raise SystemExit('Refusing to overwrite mREBEL results')
    meta=provenance(__file__);meta.update(model=MODEL,revision=REV,batchSize=1,precision='FP32',maximumNewTokens=96,
       decoding='greedy',predicateMapping=PREDICATES,probeSha256=digest((ROOT/'probes.json').read_bytes()))
    cases=build()
    if args.documents:
        from document_probes import build as document_cases
        cases=document_cases();meta['documentProbeSourceSha256']=digest((ROOT/'document_probes.py').read_bytes())
    torch.set_num_threads(4)
    with Monitor() as mon:
        guard();start=time.perf_counter()
        tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REV)
        model,loading=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REV,dtype=torch.float32,output_loading_info=True)
        model=model.cpu().eval();meta['loadingInfo']=loading
        if loading.get('missing_keys') or loading.get('unexpected_keys') or loading.get('mismatched_keys'):
            raise RuntimeError('Unexpected checkpoint load mismatch: '+str(loading))
        meta['loadSeconds']=time.perf_counter()-start;meta['parameterCount']=sum(p.numel() for p in model.parameters())
        meta['decoderStartToken']=tokenizer.convert_ids_to_tokens(250058)
        def infer(text,lang):
            tokenizer.src_lang='ko_KR' if lang=='ko' else 'en_XX'
            encoded=tokenizer(text,return_tensors='pt',truncation=True,max_length=256)
            with torch.inference_mode():tokens=model.generate(**encoded,decoder_start_token_id=250058,
                forced_bos_token_id=None,max_new_tokens=96,num_beams=1,do_sample=False)
            decoded=tokenizer.decode(tokens[0],skip_special_tokens=False)
            triples=parse(decoded)
            for t in triples:
                t['headInSource']=t['head'] in text;t['tailInSource']=t['tail'] in text
            return {'decoded':decoded,'tokenIds':tokens[0].tolist(),'triples':triples,
                    'finishedWithEos':int(tokens[0][-1])==tokenizer.eos_token_id,
                    'hitTokenLimit':len(tokens[0])-1>=96,
                    'generationComplete':int(tokens[0][-1])==tokenizer.eos_token_id and len(tokens[0])-1<96}
        # Model-card example is a functional control; it is not assigned a benchmark score.
        text='The Red Hot Chili Peppers were formed in Los Angeles by Kiedis, Flea, guitarist Hillel Slovak and drummer Jack Irons.'
        start=time.perf_counter();meta['cardControl']=infer(text,'en');meta['cardControlSeconds']=time.perf_counter()-start
        save(ROOT/f'results/mrebel{suffix}-meta.partial.json',meta)
        rows=[]
        for row in cases:
            guard();start=time.perf_counter();result=dict(row)
            try:result.update(infer(row['text'],row['language']))
            except Exception as e:result['error']=repr(e)
            result['seconds']=time.perf_counter()-start;rows.append(result)
            save(ROOT/f'results/mrebel{suffix}-probes.partial.json',rows)
            print(row['id'],round(result['seconds'],2),result.get('decoded',result.get('error')),flush=True)
    meta.update(mon.result());meta['status']='complete'
    # Score only the requested entity pair and the 3 predeclared overlapping predicates.
    scored=[]
    for row in rows:
        if row['language']!='ko' or row['expectedLabel'] not in [*PREDICATES.values(),'no_relation']:continue
        gold=set() if row['expectedLabel']=='no_relation' else {row['expectedLabel']}
        pred={PREDICATES[t['relation']] for t in row.get('triples',[]) if t['relation'] in PREDICATES
              and norm(t['head'])==norm(row['subject']['text']) and norm(t['tail'])==norm(row['object']['text'])}
        if not row.get('generationComplete',False):pred=set()
        scored.append({'id':row['id'],'gold':sorted(gold),'predicted':sorted(pred),'tp':len(gold&pred),'fp':len(pred-gold),'fn':len(gold-pred)})
    tp=sum(x['tp'] for x in scored);fp=sum(x['fp'] for x in scored);fn=sum(x['fn'] for x in scored)
    p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0
    times=sorted(row['seconds'] for row in rows)
    summary={'scoredKoreanCases':len(scored),'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,
             'failures':sum('error' in r for r in rows),'unfinished':sum(not r.get('generationComplete',False) for r in rows),
             'p50Seconds':times[len(times)//2],'p95Seconds':times[math.ceil(.95*len(times))-1],
             'triples':sum(len(r.get('triples',[])) for r in rows),
             'unalignedTriples':sum(not(t['headInSource'] and t['tailInSource']) for r in rows for t in r.get('triples',[]))}
    save(target,{'meta':meta,'summary':summary,'pairScores':scored,'probes':rows});print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
