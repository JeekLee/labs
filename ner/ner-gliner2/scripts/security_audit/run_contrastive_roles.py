"""One matched-step control vs contrast-augmentation experiment, stock GLiNER2."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
import run_sft as ex
from local_runtime import Runtime,write_json
from config.security_audit.contrastive import make_contrasts,as_golds
from config.security_audit.data import to_training_examples
from gliner2.training.trainer import ExtractorTrainer,TrainingConfig
from gliner2.training.data import TrainingDataset

OUT=ROOT/'outputs/security_audit_contrastive'
DATA_PATH=ROOT/'experiments/data/security_audit/contrastive_roles_v1.json'
REVISION='7b005274e82da37dcf1f5fd9d6a2ef413c6a004c'


def challenge_golds(rows):
    return {'paragraphs':[{'gold':g,'doc_id':r['id'],'doc_kind':'narrative','doc_type':r['family'],'variant':'n/a'}
                          for r,g in zip(rows,as_golds(rows))],'records':[]}


def challenge_score(golds,preds,rows,ontology):
    from config.security_audit.evaluate import score_relations
    results={}
    for family in sorted({r['family'] for r in rows}):
        indices=[i for i,r in enumerate(rows) if r['family']==family]
        s=score_relations([preds['relations'][i] for i in indices],[golds['paragraphs'][i]['gold'] for i in indices])
        forbidden=sum(len(set(map(tuple,rows[i]['forbidden']))&preds['relations'][i]) for i in indices)
        s['forbidden_predictions']=forbidden
        s['forbidden_opportunities']=sum(len(rows[i]['forbidden']) for i in indices)
        results[family]=s
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-units',dest='aligned_units',action='store_true')
    parser.add_argument('--legacy-unaligned',dest='aligned_units',action='store_false',help='Reproduce the first dataset with 64 dropped relations')
    parser.set_defaults(aligned_units=True)
    parser.add_argument('--reuse-control-run',type=Path)
    args=parser.parse_args()
    global OUT,DATA_PATH
    if args.aligned_units:
        OUT=ROOT/'outputs/security_audit_contrastive_v2'
        DATA_PATH=ROOT/'experiments/data/security_audit/contrastive_roles_v2.json'
    if args.reuse_control_run and not args.aligned_units:raise SystemExit('Control reuse is only supported for the alignment correction')
    reused=json.loads((args.reuse_control_run/'result.json').read_text()) if args.reuse_control_run else None
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(2);torch.set_float32_matmul_precision('high');torch.cuda.init()
    probe=torch.ones(8,device='cuda');assert (probe@probe).item()==8;del probe
    ex.DEVICE='cuda';ex.REVISION=REVISION
    o=ex.load_ontology();splits=ex.split_docs(ex.load_docs());golds={k:ex.golds_for(v,o) for k,v in splits.items()}
    train=make_contrasts('train',32,aligned_units=args.aligned_units);challenge=make_contrasts('challenge',16)
    held=challenge_golds(challenge)
    train_people={x['gold'].text[a:b] for x in golds['train']['paragraphs'] for a,b,t in x['gold'].spans if t=='Person'}
    train_people|={r['text'][a:b] for r in train for a,b,t in r['spans'] if t=='Person'}
    assert not train_people & {r['text'][a:b] for r in challenge for a,b,t in r['spans'] if t=='Person'}
    write_json(DATA_PATH,{'version':2 if args.aligned_units else 1,'seed_train':671,'seed_challenge':991,'train':train,'challenge':challenge})
    manifest={'revision':REVISION,'baseline_adapter_sha256':hashlib.sha256((ROOT/'outputs/security_audit_gb10_v2/final/adapter_model.safetensors').read_bytes()).hexdigest(),
              'data_sha256':hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),'seed':42,'batch_size':8,'dtype':'bf16','device':torch.cuda.get_device_name(0),
              'augmentation_count':len(train),'challenge_count':len(challenge),
              'library_modified':False,'relation_descriptions_used':False,
              'inference_normalization':True,'original_training_normalization':False}
    if args.aligned_units:manifest.update(aligned_units=True,control_source_run=str(args.reuse_control_run))
    if (OUT/'manifest.json').exists() and json.loads((OUT/'manifest.json').read_text())!=manifest:raise RuntimeError('Existing run has different configuration')
    write_json(OUT/'manifest.json',manifest)
    surfaces={(x['gold'].text[s:e],t) for x in golds['train']['paragraphs'] for s,e,t in x['gold'].spans}
    result={'run':manifest,'conditions':{},'challenge':{},'training':{},'fixed_baseline':json.loads((ROOT/'experiments/results/security_audit_grade_normalized.json').read_text())['conditions']['adapter']}
    # Baseline only needs the new challenge; dev/eval scores already exist for this frozen adapter.
    if (OUT/'baseline_challenge.json').exists():result['challenge']['baseline']=json.loads((OUT/'baseline_challenge.json').read_text())
    else:
        model=ex.load_model(ROOT/'outputs/security_audit_gb10_v2/final');runtime=Runtime(OUT/'baseline','cuda',normalize_grade_values=True)
        preds=runtime.predict(model,held,o,'baseline','challenge')
        result['challenge']['baseline']=challenge_score(held,preds,challenge,o)
        write_json(OUT/'baseline_challenge.json',result['challenge']['baseline']);runtime.stop.set()
        del model,runtime;gc.collect();torch.cuda.empty_cache()
    for condition in ('control','augmented'):
        if condition=='control' and reused:
            assert reused['training']['control']['steps']==578
            assert reused['run']['baseline_adapter_sha256']==manifest['baseline_adapter_sha256']
            result['conditions']['control']=reused['conditions']['control']
            result['training']['control']=reused['training']['control']
            result['challenge']['control']=reused['challenge']['control']
            continue
        directory=OUT/condition;directory.mkdir(exist_ok=True)
        if not (directory/'train_summary.json').exists():
            model=ex.load_model();processor=model.processor
            def unalignable(text,values):return {v['value'] for v in processor.find_unalignable_entities(text,{'value':list(values)})} if values else set()
            original,stats=to_training_examples([x['gold'] for x in golds['train']['paragraphs']],[x['gold'] for x in golds['train']['records']],o,unalignable)
            extra,extra_stats=to_training_examples(as_golds(train),[],o,unalignable)
            if args.aligned_units:
                assert extra_stats['relations_dropped']==0 and extra_stats['misaligned']==0, extra_stats
            print('[data]',condition,'augmentation',extra_stats,flush=True)
            steps=2*((len(original)+len(extra))//8)
            examples=original+(extra if condition=='augmented' else [])
            config=TrainingConfig(output_dir=str(directory),num_epochs=2,max_steps=steps,batch_size=8,use_lora=True,save_adapter_only=True,
                                  eval_strategy='no',num_workers=0,pin_memory=False,seed=42,logging_steps=50,fp16=False,bf16=True)
            runtime=Runtime(directory,'cuda',normalize_grade_values=True)
            trainer=ExtractorTrainer(model,config);handle=model.register_forward_pre_hook(lambda *_:runtime.check())
            runtime.progress={'stage':condition+'/training','pid':os.getpid()}
            summary=trainer.train(train_data=TrainingDataset(examples));handle.remove();runtime.stop.set()
            write_json(directory/'train_summary.json',{'steps':summary['total_steps'],'seconds':summary['total_time_seconds'],
                'examples':len(examples),'original_stats':stats,'augmentation_stats':extra_stats if condition=='augmented' else None})
            del model,trainer,processor,examples,original,extra,unalignable,runtime;gc.collect();torch.cuda.empty_cache()
        result['training'][condition]=json.loads((directory/'train_summary.json').read_text())
        model=ex.load_model(directory/'final');runtime=Runtime(directory,'cuda',normalize_grade_values=True)
        result['conditions'][condition]={}
        for split in ('dev','eval'):
            preds=runtime.predict(model,golds[split],o,condition,split)
            s=ex.score(golds[split],preds,o,surfaces);result['conditions'][condition][split]=s
            print('[eval]',condition,split,'relation',s['relations']['overall'],'choices',s['records']['choice_overall'],flush=True)
            write_json(OUT/'metrics.json',result)
        preds=runtime.predict(model,held,o,condition,'challenge')
        result['challenge'][condition]=challenge_score(held,preds,challenge,o)
        runtime.stop.set();del model,runtime;gc.collect();torch.cuda.empty_cache()
        write_json(OUT/'metrics.json',result)
    result['elapsed_seconds']=time.perf_counter()-started
    write_json(OUT/'result.json',result);write_json(OUT/'COMPLETED.json',{'complete':True})
    print('COMPLETE',result['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
