"""Behavior checks for annotation positions and scoring, independent of model weights."""
import copy
from dataset import build
from report import score
from run import validate

rows=build()
for row in rows:validate(row['text'],row)
perfect=[dict(id=r['id'],prediction=dict(entities=r['entities'],relations=r['relations']),seconds=0.0) for r in rows]
s=score(rows,perfect)
assert s['entities']['f1']==1 and s['relations']['f1']==1
s=score(rows,[])
assert s['entities']['recall']==0 and s['relations']['recall']==0 and s['missingOutputs']==len(rows)
bad=copy.deepcopy(perfect)
index=next(i for i,r in enumerate(rows) if r['id']=='negated_affiliation')
bad[index]['prediction']['relations'][0]['polarity']='affirmed'
s=score(rows,bad)
assert s['relations']['fp']==1 and s['relations']['fn']==1
assert s['unmatchedAffirmedAuthorEdges']==1
invalid=copy.deepcopy(rows[0]);invalid['entities'][0]['start']+=1
try:validate(invalid['text'],invalid)
except AssertionError:pass
else:raise AssertionError('Invalid mention offsets were accepted')
print('Passed: gold offsets, perfect/missing scoring, polarity mismatch, invalid spans.')
