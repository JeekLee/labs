from types import SimpleNamespace

import pytest

from config.security_audit.normalization import normalize_grades, restore_records


def test_only_grades_change_and_every_original_boundary_roundtrips():
    original = 'ID-Ⅱ / 第Ⅱ章 / Ⅱ급 김하늘 / Ⅲ급 이민수 / II급'
    mapped = normalize_grades(original)
    assert mapped.text == 'ID-Ⅱ / 第Ⅱ章 / II급 김하늘 / III급 이민수 / II급'
    for i in range(len(original) + 1):
        assert mapped.original_span(*mapped.normalized_span(i, i)) == (i, i)
    start = mapped.text.index('김하늘')
    a, b = mapped.original_span(start, start + 3)
    assert original[a:b] == '김하늘'
    assert mapped.surface(mapped.text.index('III급'), mapped.text.index('III급') + 4) == 'Ⅲ급'
    with pytest.raises(ValueError, match='cuts through'):
        mapped.original_span(mapped.text.index('III급') + 1, mapped.text.index('III급') + 4)


def test_mixed_original_spellings_need_offsets_and_choices_use_schema_spelling():
    mapped = normalize_grades('Ⅱ급 / II급')
    spec = SimpleNamespace(fields=[SimpleNamespace(name='grade', choices=('Ⅰ급','Ⅱ급','Ⅲ급')),
                                  SimpleNamespace(name='literal', choices=None)])
    result = restore_records(mapped, {'grade': {'text': 'II급', 'start': 0, 'end': 1},
        'literal': [{'text': 'II급', 'start': 0, 'end': 3}, {'text': 'II급','start':6,'end':9}]}, spec)
    assert result == {'grade': 'Ⅱ급', 'literal': ['Ⅱ급','II급']}
    with pytest.raises(ValueError, match='Ambiguous'):
        mapped.restore_surface('II급')


def test_training_targets_and_schema_choices_normalize_together_without_mutation():
    from config.security_audit.data import ParagraphGold, RecordGold, to_training_examples
    from config.security_audit.ontology import load_ontology
    from gliner2.training.trainer import ExtractorDataset
    original = 'Ⅲ급 김하늘'
    p = ParagraphGold(original, [(3,6,'Person')], [])
    r = RecordGold('clearance', original, {'인가등급':'Ⅲ급','인가 대상자':['김하늘']})
    examples, _ = to_training_examples([p],[r],load_ontology(),normalize_grade_values=True)
    dataset = ExtractorDataset(examples,shuffle=False)
    text,schema = dataset[1]
    assert text == 'III급 김하늘'
    grade = schema['json_structures'][0]['clearance']['인가등급']
    assert grade == {'value':'III급','choices':['I급','II급','III급']}
    assert examples[0].entities['Person'][0]['start'] == 5
    assert p.text == original and r.fields['인가등급'] == 'Ⅲ급'
