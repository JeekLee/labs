"""Prediction resumes reuse exact inputs and reject mismatched checkpoints."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/security_audit'))
from local_runtime import Runtime


class Model:
    calls = 0

    def extract_entities(self, text, *args, **kwargs):
        self.calls += 1
        return {'entities': {'Person': [{'start': 0, 'end': len(text)}]}}

    def extract(self, text, schema):
        self.calls += 1
        return {'entry': [{'name': text}]}


def test_prediction_resume_and_input_guard(tmp_path, monkeypatch):
    import gliner2.joint_ie as joint

    class Engine:
        def __init__(self, *args, **kwargs): pass
        def extract(self, *args, **kwargs):
            return SimpleNamespace(to_dict=lambda: {'entities': [], 'relations': []})

    monkeypatch.setattr(joint, 'JointIEEngine', Engine)
    ontology = SimpleNamespace(joint_schema=lambda *a, **k: None, records={'entry': None},
                              record_schema=lambda *a: None, extract_labels=lambda: {'Person': 'person'})
    paragraph = SimpleNamespace(text='Kim')
    record = SimpleNamespace(text='Kim', record='entry')
    golds = {'paragraphs': [{'doc_id': 'a', 'doc_kind': 'ledger', 'gold': paragraph}],
             'records': [{'doc_id': 'a', 'gold': record}]}
    runtime = Runtime.__new__(Runtime)
    runtime.directory, runtime.device, runtime.failure = tmp_path, 'cpu', None
    model = Model()
    first = runtime.predict(model, golds, ontology, 'base', 'eval')
    assert model.calls == 2
    second = runtime.predict(model, golds, ontology, 'base', 'eval')
    assert first == second
    assert model.calls == 2
    paragraph.text = 'Lee'
    with pytest.raises(RuntimeError, match='input mismatch'):
        runtime.predict(model, golds, ontology, 'base', 'eval')


def test_normalized_runtime_restores_entities_relations_and_record_values(tmp_path, monkeypatch):
    import gliner2.joint_ie as joint
    original = 'Ⅱ급 구역 김하늘'
    model_text = 'II급 구역 김하늘'

    class Engine:
        def __init__(self, *args, **kwargs): pass
        def extract(self, text, *args, **kwargs):
            assert text == model_text
            return SimpleNamespace(to_dict=lambda: {
                'entities': [{'id':'p','text':'김하늘','start':7,'end':10},
                             {'id':'f','text':'II급 구역','start':0,'end':6}],
                'relations':[{'head':'p','type':'BELONGS_TO','tail':'f'}]})

    class NormalizedModel:
        def extract_entities(self, text, *args, **kwargs):
            assert text == model_text
            return {'entities':{'Person':[{'start':7,'end':10}]}}
        def extract(self, text, schema, **kwargs):
            assert text == model_text and kwargs['include_spans']
            return {'entry':[{'grade':{'text':'II급','start':0,'end':1},
                              'place':{'text':'II급 구역','start':0,'end':6}}]}

    monkeypatch.setattr(joint, 'JointIEEngine', Engine)
    def schema(*args, **kwargs):
        assert kwargs['normalize_grade_values']
        return None
    ontology=SimpleNamespace(joint_schema=lambda *a,**k:None,record_schema=schema,
        records={'entry':SimpleNamespace(fields=[SimpleNamespace(name='grade',choices=('Ⅰ급','Ⅱ급','Ⅲ급')),
                                                SimpleNamespace(name='place',choices=None)])},
        extract_labels=lambda:{'Person':'person'})
    golds={'paragraphs':[{'doc_id':'a','doc_kind':'ledger','gold':SimpleNamespace(text=original)}],
           'records':[{'doc_id':'a','gold':SimpleNamespace(text=original,record='entry')}]}
    runtime=Runtime.__new__(Runtime)
    runtime.directory,runtime.device,runtime.failure=tmp_path,'cpu',None
    runtime.normalize_grade_values=True
    result=runtime.predict(NormalizedModel(),golds,ontology,'adapter','eval')
    assert result['entities']==[{(6,9,'Person')}]
    assert result['relations']==[{('김하늘','BELONGS_TO','Ⅱ급 구역')}]
    assert result['records']==[{'grade':'Ⅱ급','place':'Ⅱ급 구역'}]
