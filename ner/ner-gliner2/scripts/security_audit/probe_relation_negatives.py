"""Verify stock collator/loss behavior without modifying library or model weights."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
from gliner2 import AutoExtractor
from gliner2.training.trainer import ExtractorCollator,ExtractorDataset
from config.security_audit.data import ParagraphGold,to_training_examples
from config.security_audit.ontology import load_ontology
from config.security_audit.contrastive import make_contrasts,as_golds

torch.set_num_threads(4);torch.set_num_interop_threads(2);torch.cuda.init()
x=torch.ones(8,device='cuda');assert (x@x).item()==8
model=AutoExtractor.from_pretrained('fastino/gliner2.5-multi-v1',revision='7b005274e82da37dcf1f5fd9d6a2ef413c6a004c')
from config.extractors import kiwi_word_splitter
model.set_word_splitter(kiwi_word_splitter);model.to('cuda')
# Freeze only randomized role ordering for this inspection (training experiment keeps defaults).
model.processor.sampling_config.swap_head_tail_prob=0.0
o=load_ontology();row=make_contrasts('train',1)[0];mixed=as_golds([row])[0]
negative=ParagraphGold(mixed.text,mixed.spans,[])
report={'inspection_swap_head_tail_prob':0.0}
for label,gold in [('empty_only',negative),('mixed',mixed)]:
    examples,_=to_training_examples([gold],[],o)
    ds=ExtractorDataset(examples,shuffle=False)
    batch=ExtractorCollator(model.processor,is_training=True,architecture='boundary')([ds[0]])
    queries=[q.task_name for q in batch.query_layouts[0].queries if q.task_type=='relations']
    report[label]={'relation_queries':queries,'schema':ds[0][1]}
    if label=='mixed':
        captured={};original_loss=model._relation_loss;original_score=model.relation_scorer.forward
        def score(text_states,relation_states,candidates,pairs):
            captured['pairs']=pairs
            return original_score(text_states,relation_states,candidates,pairs)
        def loss(batch,core,candidates,targets=None):
            captured['rel_specs']=core['rel_specs'];captured['targets']=targets
            value=original_loss(batch,core,candidates,targets)
            captured['loss']=None if value is None else float(value)
            return value
        model.relation_scorer.forward=score;model._relation_loss=loss
        model.train()
        with torch.no_grad():model(batch.to('cuda'),gold_injection_prob=1.0)
        pairs=captured['pairs'];targets=captured['targets'].edge_targets
        positives,gold_mask=targets[:2]
        records=[]
        for j in range(pairs.relation_index.numel()):
            b=int(pairs.batch_index[j]);q=int(pairs.relation_index[j])
            coords=[int(v[j]) for v in (pairs.head_start,pairs.head_end,pairs.tail_start,pairs.tail_end)]
            valid=bool(pairs.pair_mask[j]) if pairs.pair_mask is not None else True
            matched=bool(((positives[b,q]==torch.tensor(coords,device=positives.device)).all(-1)&gold_mask[b,q]).any())
            name=captured['rel_specs'][b][q]['spec'].relation_type
            tokens=batch.text_tokens[b]
            def surface(a,z):return ''.join(tokens[a:z])
            records.append({'relation':name,'head_tokens':tokens[coords[0]:coords[1]],'tail_tokens':tokens[coords[2]:coords[3]],'coords':coords,'target':matched,'valid':valid})
        report[label]['gold_edge_coordinates']={captured['rel_specs'][0][q]['spec'].relation_type: positives[0,q][gold_mask[0,q]].cpu().tolist() for q in range(positives.shape[1])}
        report[label]['text_tokens']=batch.text_tokens
        report[label].update({'relation_loss':captured['loss'],'candidate_pair_count':len(records),'positive_pair_count':sum(r['target'] and r['valid'] for r in records),'negative_pair_count':sum(not r['target'] and r['valid'] for r in records),'pairs':records,'intended_negative':row['forbidden']})
        model.relation_scorer.forward=original_score;model._relation_loss=original_loss
out=ROOT/'outputs/security_audit_contrastive';out.mkdir(parents=True,exist_ok=True)
(out/'negative_probe.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n')
print(json.dumps({k:{a:b for a,b in v.items() if a not in ('schema','pairs','text_tokens')} for k,v in report.items() if isinstance(v,dict)},ensure_ascii=False,indent=1))
