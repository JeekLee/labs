"""Behavior checks for oracle markers, relation metrics, parsing and linkage evaluation."""
from probes import build,marked
from run_korean_re import metrics
from run_mrebel import parse
from run_linkage import scores,truth,baseline
from linkage_data import build as linkage
from document_probes import build as documents

rows=build()
assert marked(rows[0])=='<subj>김도윤</subj>은 <obj>새봄상사</obj> 직원이다.'
reverse=next(r for r in rows if r['id']=='reverse')
assert marked(reverse)=='<obj>김도윤</obj>은 <subj>새봄상사</subj> 직원이다.'
s=metrics([{'expectedLabel':'no_relation','prediction':'per:employee_of','seconds':1},
           {'expectedLabel':'per:employee_of','prediction':'per:employee_of','seconds':1}])
assert s['tp']==1 and s['fp']==1 and s['fn']==0
assert parse('<s>tp_XX <triplet> 김도윤 <per> 새봄상사 <org> employer </s>')[0]['head']=='김도윤'
assert scores({('a','b')},{('a','b'),('a','c')})['fp']==1
d=linkage();assert len(truth(d['test']))==72
assert not ({r['gold_id'] for r in d['train']}&{r['gold_id'] for r in d['test']})
assert scores(truth(d['test']),baseline(d['test'],'phone_only'))['fp']>0
for row in documents():
    assert row['subject']['end']<=row['text'].index('.')
    assert row['object']['start']>row['text'].index('.')
print('Passed marker direction, no_relation FP accounting, triplet parsing, split isolation and shared-contact negatives.')
