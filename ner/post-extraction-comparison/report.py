"""Score exact spans and typed, qualified relations; failures remain in denominator."""
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent

def entity_key(e):return (e['type'],e['start'],e['end'])

def relation_set(es,rs):
    return {(entity_key(es[r['head']]),r['type'],entity_key(es[r['tail']]),r['polarity'],r['attribution']) for r in rs}

def counts(gold,pred):return {'tp':len(gold&pred),'fp':len(pred-gold),'fn':len(gold-pred)}

def metric(c):
    tp,fp,fn=(c[k] for k in ('tp','fp','fn'))
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    return {**c,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0}

def aggregate(items):return metric({k:sum(x[k] for x in items) for k in ('tp','fp','fn')})

def score(data,outputs):
    by_id={x['id']:x for x in outputs}
    assert len(by_id)==len(outputs),'Duplicate prediction IDs'
    assert set(by_id)<=set(x['id'] for x in data),'Unexpected prediction ID'
    entities=[];relations=[];positive=[];gold_mentions=[];details=[];false_assertions=0
    for row in data:
        output=by_id.get(row['id'],{})
        pred=output.get('prediction',{'entities':[],'relations':[]})
        ge={entity_key(e) for e in row['entities']};pe={entity_key(e) for e in pred['entities']}
        gr=relation_set(row['entities'],row['relations']);pr=relation_set(pred['entities'],pred['relations'])
        ec,rc=counts(ge,pe),counts(gr,pr);entities.append(ec);relations.append(rc)
        if row['relations'] and all(r['polarity']=='affirmed' and r['attribution']=='author' for r in row['relations']):positive.append(rc)
        if 'goldMentionRelations' in pred:gold_mentions.append(counts(gr,relation_set(row['entities'],pred['goldMentionRelations'])))
        false_assertions+=sum(r[3:] == ('affirmed','author') for r in pr-gr)
        details.append({'id':row['id'],'entity':metric(ec),'relation':metric(rc),'error':output.get('error'),
                        'missingRelations':[list(x) for x in sorted(gr-pr)],'extraRelations':[list(x) for x in sorted(pr-gr)]})
    times=[x['seconds'] for x in outputs]
    return {'samples':len(data),'completedOutputs':len(outputs),'failures':sum('error' in x for x in outputs),
            'missingOutputs':len(data)-len(outputs),'entities':aggregate(entities),'relations':aggregate(relations),
            'positiveDirectRelations':aggregate(positive),'goldMentionRelations':aggregate(gold_mentions) if gold_mentions else None,
            'unmatchedAffirmedAuthorEdges':false_assertions,'secondsTotal':sum(times),'secondsMedian':statistics.median(times) if times else None,
            'details':details}

def main():
    data=json.loads((ROOT/'dataset.json').read_text());scores={}
    for arm in ['pipeline','joint','llm']:
        p=ROOT/'results'/f'{arm}.jsonl'
        if p.exists():scores[arm]=score(data,[json.loads(line) for line in p.read_text().splitlines()])
    (ROOT/'results'/'summary.json').write_text(json.dumps(scores,ensure_ascii=False,indent=2)+'\n')
    lines=['# 합성 한국어 게시물 추출 비교 결과','','2026-12-10. 합성 20문장 smoke 실행. 독립 검수·학습·튜닝 없이 실행했으며 운영 성능 추정치가 아니다.','',
      '| 비교군 | 완료/전체 | 오류 | 객체 P/R/F1 | 전체 관계 P/R/F1 | 직접 긍정 관계 F1 | 입력당 중앙 시간 |',
      '| --- | --- | --- | --- | --- | --- | --- |']
    for arm,s in scores.items():
        def f(m):return '/'.join(f'{m[k]:.3f}' for k in ['precision','recall','f1'])
        label=arm+' (진단 필요)' if arm=='pipeline' else arm
        lines.append(f"| {label} | {s['completedOutputs']}/{s['samples']} | {s['failures']} | {f(s['entities'])} | {f(s['relations'])} | {s['positiveDirectRelations']['f1']:.3f} | {s['secondsMedian']:.2f}s |")
    lines+=['','GLiREL은 공식 영어 예제의 높은 score도 재현하지 못했다. 한국어 0점으로 모델 능력을 비교하지 않고 유효 기준선 판정을 보류한다. 상세 진단은 INTERPRETATION.md와 results/glirel-official-control.json을 본다.','',
      '전용 모델은 CPU·FP32·4 threads, LLM은 기존 GPU 서비스다. 로드 시간과 다운로드는 표의 시간에서 제외했다.',
      'GLiREL pipeline 시간에는 예측 Mention과 gold Mention의 관계 추론 두 번이 포함된다. 속도 순위로 해석하지 않는다.',
      '전체 관계는 polarity/attribution까지 정확 일치해야 한다. 전용 모델의 기본 출력은 affirmed/author로 매핑했다.',
      '직접 긍정 관계 점수는 해당 정답만 있는 문장 부분집합이며, 부정·인용 지원 차이를 분리하기 위한 보조 지표다.',
      '오류/누락 입력도 정답 분모에 남긴다. 명시된 관계가 없는 질문·동시등장 사례의 오탐은 전체 FP에 포함한다.','',
      '점수는 계약 검증을 통과한 출력 기준이다. 실패 입력은 빈 출력으로 채점한다. 따라서 LLM 객체 precision 1.0은 원시 응답 전체의 정확도를 뜻하지 않는다. 실패 응답에는 PHONE 오추출도 있다.','',
      '## 조건별 기록','']
    for arm,s in scores.items():
        lines += [f'### {arm}','',f"- 정답과 정확히 일치하지 않는 긍정·작성자 관계 출력: {s['unmatchedAffirmedAuthorEdges']}건 (현재 정답 기준)."]
        if s['goldMentionRelations']:
            lines += [f"- Gold Mention 입력의 관계 P/R/F1: {f(s['goldMentionRelations'])}. NER 오류를 제외한 보조 결과."]
        errors=[x for x in s['details'] if x['relation']['fp'] or x['relation']['fn'] or x['error']]
        lines += ['- 관계 오류 표본: '+', '.join(x['id'] for x in errors)+'.','']
    lines += ['## 원시 기록과 한계','',
      '- `results/<arm>.jsonl`: 원시 응답, 정규화 출력, 항목별 시간과 예외.',
      '- `results/<arm>.meta.json`: 실행 코드/데이터 hash, 패키지, 체크포인트 revision과 로드 시간.',
      '- `results/summary.json`: TP/FP/FN과 표본별 누락·추가 관계.',
      '- LLM 별칭은 qwen3-30b-a3b, 실제 mount는 Qwen3-30B-A3B-Instruct-2507이다. 로컬 다운로드 metadata의 revision은 llm.meta.json/llm-weight-provenance.json에 기록했다. 가중치 전체를 재해시하지는 않았다.',
      '- LLM은 정확 표면형을 원문에 매핑한다. 반복 표면형은 거부하도록 했지만 이번 표본에는 없다.',
      '- GLiNER NER에는 기본 분할기를, GLiREL·JointIE에는 기존 한국어 Kiwi 분할기를 쓴다. 모델 구조만 통제한 비교가 아니다.',
      '- 합성 정답은 실험 작성자가 표기했다. 실제 게시판, 계정 연결, 임베딩과 조사 성능을 평가하지 않았다.',
      '- 모델별 지원 범위와 점수가 다르므로 고정 threshold 0.5는 보정된 공통 확률이 아니다.',
      '- pipeline은 타입이 맞지 않는 원시 관계를 필터링하고 JointIE는 타입 제약으로 디코딩한다. LLM은 위반 시 전체 입력을 실패 처리한다. 어댑터를 포함한 비교이며 순수 모델 비교가 아니다.',
      '- JointIE 객체 설명은 named entity 중심, LLM은 일반 상품명도 명시적으로 허용한다. 프롬프트 문구는 완전히 통제하지 않았다.',
      '- 불일치 긍정 관계 수는 계약을 통과한 출력 기준이다. LLM 검증 실패의 원시 오생성은 별도 오류에 보존된다.',
      '- 별도 개발셋에서 임계값을 선택하고 독립 실제 게시물 평가셋으로 후속 검증해야 한다.','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({a:{k:v for k,v in s.items() if k!='details'} for a,s in scores.items()},indent=2))

if __name__=='__main__':main()
