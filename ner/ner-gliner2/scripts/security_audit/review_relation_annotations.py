"""Conservative post-hoc annotation review; never edit gold or rescore experiments.

Uses saved pattern evidence from the local relation audit. Verdicts reflect existing
explicit-fact annotation policy, not a claim that every unannotated fact is false.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from config.security_audit.ontology import load_ontology
ontology=load_ontology()
RUN=ROOT/'outputs/security_audit_grade_normalized'
source=json.loads((RUN/'relation_review_patterns.json').read_text())
reviewed=[]
for item in source['items']:
    head,rel,tail=item['triple']
    a,b=item['endpoint_types']
    # Ontology validity is checked against the existing gold entity annotations.
    pattern=item['pattern']
    if a is None or b is None or not ontology.allowed(rel,a,b):
        verdict='endpoint_or_type_mismatch'
        reason='An endpoint differs from annotated entity boundaries/types; not a proven missing gold relation.'
    elif rel=='BELONGS_TO':
        verdict='unsupported_personal_affiliation'
        reason='Ledger provenance / inspection target is not an explicit personal affiliation.'
    elif rel=='RESPONSIBLE_FOR':
        verdict='unsupported_persistent_responsibility'
        reason='Reader, checker, user, incident participant or action assignee does not establish persistent management responsibility.'
    elif rel=='CARRIED_OUT':
        verdict='unsupported_carry_out'
        reason='Paragraph states reading/use/recovery, negates confirmation of carry-out, or attributes carry-out to someone else.'
    elif rel=='POSITION_OF':
        verdict='inspection_target_as_position_employer'
        reason='A position mentioned with an inspector is not necessarily a position in the inspected unit.'
    elif rel=='LOCATED_AT':
        if (pattern[0]=='entry' and 'meta:부대' in pattern[3]) or pattern[0] in ('medium_entry','narrative'):
            verdict='annotation_scope_needs_decision'
            reason='Requires a declared policy for ledger unit as facility location / medium provenance or temporary presence vs persistent location.'
        else:
            verdict='unsupported_or_wrong_location'
            reason='Visitor affiliation or operating department is substituted for an explicit physical location.'
    elif rel=='ACCESSED':
        verdict='annotation_scope_needs_decision'
        reason='Carry-out from a facility suggests access but does not explicitly state entry; event entailment policy is unspecified.'
    else:
        raise RuntimeError(f'Unreviewed pattern: {item}')
    reviewed.append(item|{'verdict':verdict,'rationale':reason})
counts=dict(Counter(x['verdict'] for x in reviewed))
assert len(reviewed)==276 and counts['annotation_scope_needs_decision']==23
render=json.loads((RUN/'renderer_review.json').read_text())
assert len(render)==42 and all(x['relations_match'] and x['records_match'] and x['text_match'] for x in render)
report={'method':'Pattern/role grouping plus review of representative ledger rows and all narrative FP contexts; not independent double annotation.',
        'scope':'Normalized adapter eval; 276 extra triples, 42 ledger documents/314 rows regenerated in memory',
        'confirmed_gold_omissions':0,'counts':counts,'items':reviewed,
        'renderer_check':{'documents':len(render),'rows':sum(x['rows'] for x in render),'all_match':True},
        'limitations':['Regenerating labels with the same renderer verifies implementation consistency, not semantic completeness.',
          '23 scope cases require a written policy; none are automatically accepted as correct.',
          'No original document/label/prediction files or scores were changed.']}
(RUN/'annotation_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n')
(ROOT/'experiments/results/security_audit_relation_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n')
print(counts)
