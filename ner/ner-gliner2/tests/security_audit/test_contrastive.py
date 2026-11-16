from config.security_audit.contrastive import make_contrasts,as_golds
from config.security_audit.ontology import load_ontology
from config.security_audit.data import to_training_examples


def test_fixed_splits_disjoint_names_and_active_relations_for_forbidden_pairs():
    train=make_contrasts('train',32);test=make_contrasts('challenge',16)
    assert train==make_contrasts('train',32)
    names=lambda rows:{r['text'][a:b] for r in rows for a,b,t in r['spans'] if t=='Person'}
    assert not names(train)&names(test)
    for row in train+test:
        assert not set(map(tuple,row['relations']))&set(map(tuple,row['forbidden']))
        assert {r[1] for r in row['forbidden']} <= {r[1] for r in row['relations']}
        types={row['text'][a:b]:t for a,b,t in row['spans']}
        for h,k,t in row['relations']:
            assert load_ontology().allowed(k,types[h],types[t])


def test_contrast_examples_keep_relation_targets_in_standard_format():
    rows=make_contrasts('train',2)
    examples,stats=to_training_examples(as_golds(rows),[],load_ontology())
    assert len(examples)==8 and stats['misaligned']==0
    for row,example in zip(rows,examples):
        out=example.to_dict()['output']
        assert {next(iter(r)) for r in out['relations']} == {r[1] for r in row['relations']}


def test_aligned_revision_preserves_challenge_and_unit_tokenization():
    from config.extractors import kiwi_word_splitter
    original=make_contrasts('train',32)
    aligned=make_contrasts('train',32,aligned_units=True)
    assert make_contrasts('challenge',16)==make_contrasts('challenge',16,aligned_units=True)
    assert sum(a['text']!=b['text'] for a,b in zip(original,aligned))==32
    for row in aligned:
        tokens=list(kiwi_word_splitter(row['text']))
        for a,b,kind in row['spans']:
            if kind=='Unit' and row['text'][a:b] in {value for h,_,t in row['relations'] for value in (h,t)}:
                surface=row['text'][a:b]
                alone=[t for t,_,_ in kiwi_word_splitter(surface)]
                inside=[t for t,s,e in tokens if a<=s and e<=b]
                assert alone==inside
