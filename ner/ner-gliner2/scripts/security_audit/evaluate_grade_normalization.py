"""Evaluate grade normalization with a frozen adapter; never retrain or replace base results."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import run_sft as experiment
from local_runtime import Runtime, write_json
from config.security_audit.normalization import GRADE_POLICY, normalize_grades, restore_records
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=Path('outputs/security_audit_gb10_v2'))
    parser.add_argument('--run-dir', type=Path, default=Path('outputs/security_audit_grade_normalized'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    started=time.perf_counter()
    source=args.source_run.resolve();out=args.run_dir.resolve()
    if source==out: raise SystemExit('Source and evaluation folders must differ')
    previous=json.loads((source/'manifest.json').read_text())
    signature=hashlib.sha256(json.dumps({'policy':GRADE_POLICY,'source':previous['fingerprint'],
        'adapter':hashlib.sha256((source/'final/adapter_model.safetensors').read_bytes()).hexdigest(),
        'code':{str(p.relative_to(experiment.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__),Path(__file__).with_name('local_runtime.py'),
                  *sorted((experiment.ROOT/'config/security_audit').glob('*.py'))]},
        'data':[str(d) for d in experiment.load_docs()]},sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    manifest={'fingerprint':signature,'source_run':str(source),'source_fingerprint':previous['fingerprint'],
              'normalization':GRADE_POLICY,'training_repeated':False,'evaluation_dtype':'fp32',
              'posthoc_same_eval':True,'source_manifest':previous}
    if (out/'manifest.json').exists():
        if not args.resume or json.loads((out/'manifest.json').read_text())['fingerprint']!=signature:
            raise SystemExit('Existing evaluation requires --resume with matching code/data/adapter')
    else:write_json(out/'manifest.json',manifest)
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    torch.cuda.init();probe=torch.ones(8,device='cuda');assert (probe@probe).item()==8;del probe
    torch.set_float32_matmul_precision('high')
    experiment.DEVICE='cuda';experiment.REVISION=previous['checkpoint_revision']
    ontology=experiment.load_ontology();splits=experiment.split_docs(experiment.load_docs())
    golds={k:experiment.golds_for(v,ontology) for k,v in splits.items()}
    surfaces={(x['gold'].text[s:e],label) for x in golds['train']['paragraphs'] for s,e,label in x['gold'].spans}
    runtime=Runtime(out,'cuda',normalize_grade_values=True)
    conditions={};examples={};synthetic=[]
    try:
        for condition,adapter in [('zero_shot',None),('adapter',source/'final')]:
            model=experiment.load_model(adapter);conditions[condition]={}
            for split in ('dev','eval'):
                preds=runtime.predict(model,golds[split],ontology,condition,split)
                conditions[condition][split]=experiment.score(golds[split],preds,ontology,surfaces)
                write_json(out/'metrics.json',conditions)
                if split=='eval' and condition=='adapter':
                    examples={kind:experiment.example_rows(splits[split],golds[split],preds,kind,4) for kind in ('ledger','narrative')}
                score=conditions[condition][split]
                print(condition,split,{k:score[k]['overall']['f1'] for k in ('entities','relations','records')},'choice',score['records']['choice_overall'],flush=True)
            if condition=='adapter':
                schema=ontology.record_schema(model,'clearance',normalize_grade_values=True)
                for i,(grade,name) in enumerate(zip(('Ⅰ급','Ⅱ급','Ⅲ급'),('한도윤 대위','서유찬 중사','문예린 소위'))):
                    text=f'비밀취급 인가대장 / 제9998시험대대\n| 인가번호 | 인가 대상자 | 소속 | 인가등급 | 인가일 |\n|---|---|---|---|---|\n| 시험-{i+1:03} | {name} | 제9998시험대대 | {grade} | 2027. 1. 9. |'
                    mapped=normalize_grades(text)
                    with torch.inference_mode():
                        raw=model.extract(mapped.text,schema,include_spans=True).get('clearance') or [{}]
                    restored=restore_records(mapped,raw[0],ontology.records['clearance'])
                    synthetic.append({'text':text,'gold_grade':grade,'prediction':restored,'correct':restored.get('인가등급')==grade})
            del model;gc.collect();torch.cuda.empty_cache()
        result={'run':manifest,'elapsed_seconds':time.perf_counter()-started,'conditions':conditions,
                'examples':examples,'synthetic_smoke':synthetic,
                'counts':{k:{'paragraphs':len(golds[k]['paragraphs']),'records':len(golds[k]['records'])} for k in ('dev','eval')}}
        write_json(out/'result.json',result);write_json(out/'COMPLETED.json',{'complete':True})
    finally:runtime.stop.set()

if __name__=='__main__':main()
