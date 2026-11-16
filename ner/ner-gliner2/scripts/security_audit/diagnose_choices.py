"""Read-only choice-field diagnosis; preserve training/evaluation artifacts."""
import gc
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import torch
from gliner2 import AutoExtractor
from gliner2.training.trainer import ExtractorDataset, ExtractorCollator
from config.extractors import kiwi_word_splitter
from config.security_audit.data import record_examples, to_training_examples
from config.security_audit.ontology import load_ontology
from config.security_audit.storage import load_docs

OUT=ROOT/'outputs/security_audit_choice_diagnosis'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
torch.set_num_interop_threads(2)
torch.cuda.init()
probe=torch.ones(8,device="cuda")
print("CUDA probe",(probe @ probe).item(),flush=True)
del probe
torch.set_float32_matmul_precision('high')
ontology=load_ontology()
docs=load_docs(ROOT/'experiments/data/security_audit')
clearance=next(d for d in docs if d['doc_id']=='eval-046-L2')
control=next(d for d in docs if d['split']=='eval' and d['doc_type']=='medium_entry') if any(d['doc_type']=='medium_entry' for d in docs) else next(d for d in docs if d['split']=='eval' and any(r['record']=='medium_entry' for r in d['records']))
grade=record_examples(clearance,ontology)[0]
normal=record_examples(control,ontology)[0]
report={'started':perf_counter(),'grade_example':{'doc_id':clearance['doc_id'],'text':grade.text,'gold':grade.fields},'training_preprocessing':{},'experiments':[]}

def serialize(v):
    if torch.is_tensor(v):return v.detach().cpu().tolist()
    return str(v)

for condition in ('zero_shot','adapter'):
    model=AutoExtractor.from_pretrained('fastino/gliner2.5-multi-v1',revision='7b005274e82da37dcf1f5fd9d6a2ef413c6a004c')
    if condition=='adapter':model.load_adapter(str(ROOT/'outputs/security_audit_gb10_v2/final'))
    model.set_word_splitter(kiwi_word_splitter)
    model.to('cuda').float().eval()
    if condition=='zero_shot':
        report['tokenizer_encodings']={c: {'ids':model.processor.tokenizer.encode(c,add_special_tokens=False),
            'tokens':model.processor.tokenizer.tokenize(c)} for c in ('Ⅰ급','Ⅱ급','Ⅲ급','I급','II급','III급','1급','2급','3급')}
        examples,stats=to_training_examples([], [grade,normal],ontology)
        ds=ExtractorDataset(examples,shuffle=False)
        collator=ExtractorCollator(model.processor,is_training=True,architecture='boundary')
        for i,rec in enumerate((grade,normal)):
            batch=collator([ds[i]])
            report['training_preprocessing'][rec.record]={
                'raw_dataset_schema':ds[i][1],'text_tokens':batch.text_tokens,
                'structure_labels':batch.structure_labels,'schema_tokens':batch.schema_tokens_list,
                'record_specs':batch.record_specs,'targets':batch.targets,
                'query_layouts':batch.query_layouts,
                'gold_mentions_by_field':{q.role_name:[{'start':int(s),'end':int(e),
                  'tokens':batch.text_tokens[0][int(s):int(e)]} for (s,e),valid in
                  zip(batch.targets.mention_pairs[0,q.query_id],batch.targets.mention_mask[0,q.query_id]) if valid]
                  for q in batch.query_layouts[0].queries}}

            # dataclass reprs preserve target routing and selected prefix positions.
        model.processor.change_mode(False)
    original_decode=model._decode_choice_field
    original_extract=model._extract_from_batch
    active={}
    signature=inspect.signature(original_decode)
    def traced_decode(*args,**kwargs):
        bound=signature.bind(*args,**kwargs);bound.apply_defaults();b=bound.arguments
        tokens=b['batch'].text_tokens[b['sample_index']][:b['prefix_length']]
        present=[(c,model._find_choice_idx(c,tokens)) for c in b['choices']]
        scored=[(c,i) for c,i in present if i>=0]
        probs=None
        if scored:
            core=b['core'];s=b['sample_index'];q=b['query_id']
            indices=torch.tensor([(i,i+1) for _,i in scored],device='cuda').view(1,1,len(scored),2)
            logits=model.boundary_head.score_explicit_spans(core['text_states'][s:s+1],core['text_mask'][s:s+1],core['query_states'][s:s+1,q:q+1],core['query_mask'][s:s+1,q:q+1],indices)[0,0]
            probs={c:float(v) for (c,_),v in zip(scored,torch.sigmoid(logits/model.boundary_settings.pair_temperature).float().cpu())}
        result=original_decode(*args,**kwargs)
        active.setdefault('choice_decodes',[]).append({'query_id':b['query_id'],'choices':b['choices'],'prefix_indices':present,'probabilities':probs,'threshold':b['configured_threshold'] if b['configured_threshold'] is not None else b['default_threshold'],'preferred_choices':b['preferred_choices'],'result':result})
        return result
    def traced_extract(batch,*args,**kwargs):
        active['inference_tokens']=batch.text_tokens
        active['inference_specs']=str(batch.record_specs)
        active['inference_schemas']=batch.schema_tokens_list
        return original_extract(batch,*args,**kwargs)
    model._decode_choice_field=traced_decode
    model._extract_from_batch=traced_extract
    with torch.inference_mode():
        for label,replacements,rec in [('roman',{},grade),('ascii',{'Ⅰ급':'I급','Ⅱ급':'II급','Ⅲ급':'III급'},grade),('arabic',{'Ⅰ급':'1급','Ⅱ급':'2급','Ⅲ급':'3급'},grade),('control',{},normal)]:
            text=rec.text
            for a,b in replacements.items():text=text.replace(a,b)
            for threshold in (None,0.1,0.0):
                active={'condition':condition,'variant':label,'field_threshold':threshold}
                schema=model.create_schema().structure(rec.record)
                for field in ontology.records[rec.record].fields:
                    choices=[replacements.get(c,c) for c in field.choices] if field.choices else None
                    extra={'threshold':threshold} if threshold is not None and choices else {}
                    schema=schema.field(field.name,dtype=field.dtype,choices=choices,description=field.description_ko,**extra)
                active['raw_output']=model.extract(text,schema,include_confidence=True)
                report['experiments'].append(active)
                print(condition,label,threshold,json.dumps(active.get('choice_decodes',[]),ensure_ascii=False),flush=True)
    model._decode_choice_field=original_decode
    model._extract_from_batch=original_extract
    if condition=='adapter':
        replacements={'Ⅰ급':'I급','Ⅱ급':'II급','Ⅲ급':'III급'}
        normalized=[]
        schema_cache={}
        with torch.inference_mode():
            for doc in docs:
                if doc['split']!='eval':continue
                for row,rec in enumerate(record_examples(doc,ontology)):
                    fields=[f for f in ontology.records[rec.record].fields if f.choices and tuple(f.choices)==('Ⅰ급','Ⅱ급','Ⅲ급') and f.name in rec.fields]
                    if not fields:continue
                    text=rec.text
                    for before,after in replacements.items():text=text.replace(before,after)
                    if rec.record not in schema_cache:
                        schema=model.create_schema().structure(rec.record)
                        for f in ontology.records[rec.record].fields:
                            schema=schema.field(f.name,dtype=f.dtype,choices=[replacements.get(c,c) for c in f.choices] if f.choices else None,description=f.description_ko)
                        schema_cache[rec.record]=schema
                    raw=model.extract(text,schema_cache[rec.record]).get(rec.record) or [{}]
                    pred=raw[0] if isinstance(raw,list) else raw
                    for field in fields:
                        normalized.append({'doc_id':doc['doc_id'],'row':row,'record':rec.record,'field':field.name,
                            'gold':replacements[rec.fields[field.name]],'prediction':pred.get(field.name)})
        report['normalized_grade_evaluation']={'count':len(normalized),'correct':sum(x['gold']==x['prediction'] for x in normalized),
            'missing':sum(x['prediction'] in (None,'',[]) for x in normalized),'items':normalized}
        print('NORMALIZED',len(normalized),report['normalized_grade_evaluation']['correct'],flush=True)
    del model,original_decode,original_extract
    gc.collect();torch.cuda.empty_cache()
report['elapsed_seconds']=perf_counter()-report.pop('started')
(OUT/'diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=1,default=serialize)+'\n')
print('saved',OUT/'diagnosis.json',flush=True)

# Produce a compact report; promotion to experiments/results is separate.
import hashlib,json
from pathlib import Path
root=ROOT
run=root/'outputs/security_audit_choice_diagnosis'
r=json.loads((run/'diagnosis.json').read_text())
enc=r['tokenizer_encodings']
assert enc['Ⅰ급']['ids']==enc['Ⅱ급']['ids']==enc['Ⅲ급']['ids']
assert len({tuple(enc[c]['ids']) for c in ['I급','II급','III급']})==3
mentions=r['training_preprocessing']['clearance']['gold_mentions_by_field']['인가등급']
assert any(x['tokens']==['Ⅱ급'] for x in mentions)
rows=[]
for x in r['experiments']:
 trace=next((v for v in x.get('choice_decodes',[]) if v['choices'] in (['Ⅰ급','Ⅱ급','Ⅲ급'],['I급','II급','III급'],['1급','2급','3급'],['비밀용','일반용'])),None)
 if trace:
  assert all(index>=0 for _,index in trace['prefix_indices'])
  rows.append({'condition':x['condition'],'variant':x['variant'],'configured_field_threshold':x['field_threshold'],'decode':trace,'raw_output':x['raw_output']})
normalized=r['normalized_grade_evaluation']
assert normalized['count']==173 and normalized['correct']==173 and normalized['missing']==0
summary={'purpose':'Post-hoc read-only diagnosis, not a replacement for the original evaluation',
 'base_model':'fastino/gliner2.5-multi-v1','revision':'7b005274e82da37dcf1f5fd9d6a2ef413c6a004c',
 'adapter_sha256':hashlib.sha256((root/'outputs/security_audit_gb10_v2/final/adapter_model.safetensors').read_bytes()).hexdigest(),
 'original_run_fingerprint':json.loads((root/'outputs/security_audit_gb10_v2/manifest.json').read_text())['fingerprint'],
 'tokenizer_encodings':enc,'training_gold_schema':r['training_preprocessing']['clearance']['raw_dataset_schema'],
 'grade_gold_mentions':mentions,'experiments':rows,'normalized_grade_evaluation':normalized,
 'original_grade_evaluation':{'count':173,'correct':0,'missing':173},'elapsed_seconds':r['elapsed_seconds'],
 'limitations':['Post-hoc evaluation on the same eval examples; not independent validation',
  'Normalization changes text and schema together; stage-specific effects are not separated',
  'Roman-to-ASCII changes string length; entity offsets require mapping before production use',
  'No training or adapter modifications; original experiment scores remain unchanged']}
(run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1)+'\n')
print('diagnostic assertions passed')
