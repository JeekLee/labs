"""Report separate experimental tasks without treating their F1 values as interchangeable."""
import itertools
import json
from pathlib import Path
from common import ROOT,save
from run_korean_re import metrics

def load(name):
    path=ROOT/'results'/f'{name}.json'
    return json.loads(path.read_text()) if path.exists() else None

def f(value):return '미완료' if value is None else f'{value:.3f}'

def main():
    fixed=load('korean-re');dynamic=load('korean-re-dynamic');documents=load('korean-re-documents')
    rich=load('linkage');sparse=load('linkage-sparse');mrebel=load('mrebel');mrebel_docs=load('mrebel-documents')
    result={};lines=['# 관계 추출·문서 간 연결 후속 결과','','합성 진단과 공개 benchmark 표본을 분리한 CPU 실험이다. 새 모델을 학습하지 않았다. 실제 게시판 운영 성능을 보장하지 않는다.','',
    '## 한국어 BERT 관계 분류','',
    '입력에는 주체/대상 위치가 주어진다. NER나 동일 객체 판단을 포함한 end-to-end 점수가 아니다.','',
    '| 조건 | 입력 수 | 관계 P/R/F1 | 분류 accuracy | p50 / p95 (초, 쌍당) |',
    '| --- | --- | --- | --- | --- |']
    for name,r in [('공개 KLUE dev 표본·고정 padding',fixed),('동일 표본·dynamic padding',dynamic),('복수문장 진단·dynamic padding',documents)]:
        if not r:continue
        s=r['summary']['koreanProbes' if r is documents else 'benchmark']
        result[name]=s
        lines.append(f"| {name} | {s['n']} | {f(s['precision'])}/{f(s['recall'])}/{f(s['f1'])} | {f(s['accuracy'])} | {f(s['p50Seconds'])} / {f(s['p95Seconds'])} |")
    if fixed:
        s=fixed['summary']['koreanProbes'];result['syntheticKoreanPairProbes']=s
        lines+=['',f"별도 합성 한국어 scored 10개: P/R/F1={f(s['precision'])}/{f(s['recall'])}/{f(s['f1'])}, accuracy={f(s['accuracy'])}.",
        f"공개 표본에서 128토큰을 넘은 입력은 {sum(r['truncated'] for r in fixed['benchmark'])}/120개였다.",
        '공개 dev가 체크포인트 개발에 쓰였는지는 불명확하므로 독립 일반화 성능으로 해석하지 않는다.',
        '부정·질문은 긍정 관계로 채택하지 않는다는 probe 정의에 따라 no_relation으로 평가했다. 기존 모델은 polarity 필드를 출력하지 않는다.']
    if fixed and dynamic:
        old={r['id']:r for r in fixed['benchmark']+fixed['probes']};new={r['id']:r for r in dynamic['benchmark']+dynamic['probes']}
        assert set(old)==set(new)
        agreement=sum(old[k].get('prediction')==new[k].get('prediction') for k in old)
        result['paddingPredictionAgreement']={'same':agreement,'total':len(old)}
        lines += [f"padding 변경 전후 label 일치는 {agreement}/{len(old)}개였다. 측정 당시 머신에는 다른 작업도 있어 전용 성능 benchmark는 아니다."]
    lines+=['','## mREBEL 전용 생성 모델','','mREBEL은 원문에서 객체와 삼중항을 생성한다. BERT는 객체 쌍이 주어진다. 입력 조건과 출력 스키마가 달라 단순 모델 순위로 비교하지 않는다.']
    if mrebel:
        s=mrebel['summary'];result['mrebel']=s
        common_labels=set(mrebel['meta']['predicateMapping'].values())|{'no_relation'}
        comparable=metrics([r for r in fixed['probes'] if r['language']=='ko' and r['expectedLabel'] in common_labels]) if fixed else None
        result['bertOnOverlappingLabelProbeSubset']=comparable
        lines += ['',f"- 전체 17개 probe, overlap 한국어 {s['scoredKoreanCases']}개에서 target pair 관계 P/R/F1={f(s['precision'])}/{f(s['recall'])}/{f(s['f1'])}.",
          f"- 전체 probe p50/p95={f(s['p50Seconds'])}/{f(s['p95Seconds'])}초/문서, 실패 {s['failures']}, 미완성 생성 {s['unfinished']}.",
          f"- 삼중항 {s['triples']}개 중 객체 문자열이 원문에 없는 삼중항 {s['unalignedTriples']}개. 문자열 존재는 의미적 근거의 정확성을 보장하지 않는다.",
          '- 점수는 employer/headquarters location/residence의 사전 선언 매핑과 요청한 객체 쌍에만 해당한다. 다른 생성 관계의 전체 정밀도를 뜻하지 않는다.',
          '- 부정·질문에서 employer를 생성했고, distractor에서 윤하린과 새봄상사를 잘못 연결했다.',
          '- 일부 한국어 사람·회사도 concept 타입으로 출력했다. 객체 타입 정확도와 qualifier는 이 관계 점수에 포함하지 않았다.',
          '- 공식 영어 control에서 삼중항이 나왔다는 것은 로딩/생성/parser 기능 확인이지 재현 benchmark 통과를 뜻하지 않는다.']
    if mrebel_docs:
        s=mrebel_docs['summary'];result['mrebelDocumentProbes']=s
        lines += ['',f"별도 복수문장 진단 5개: 요청 객체 쌍/3개 관계 범위의 P/R/F1={f(s['precision'])}/{f(s['recall'])}/{f(s['f1'])}, p50={f(s['p50Seconds'])}초/문서.",
          '소속·본사 소재지는 출력했지만 거주지를 place of birth로 바꿨고 부정문에서도 employer를 출력했다.',
          '다른 사람이 소속된 문장에서는 그 사람의 관계를 생성했다. 이는 요청한 사람의 관계와 구분해 원시 출력에 보존했다.',
          'place of birth처럼 사전 매핑 밖의 잘못된 관계는 위 제한 F1의 FP에는 포함되지 않는다. 이 수치가 전체 생성 정확도라는 뜻은 아니다.']
    lines+=['','## 문서 간 동일 객체 연결','','공개 게시물에서 필드를 추출한 실험이 아니라 이미 구조화된 합성 인물 레코드다. train 240개, dev 72개, test 72개. test의 동일인 정답 쌍은 72개다.','',
      '| 속성 조건 | 방법 | P/R/F1 | FP / FN |', '| --- | --- | --- | --- |']
    for name,r in [('이름·생년월일·전화·도시',rich),('이름·전화만',sparse)]:
        if not r:continue
        result[name]=r['summary']
        for method,key in [('Splink','splink'),('보수적 규칙','conservativeRule'),('전화 동일 규칙','phoneOnlyRule')]:
            s=r['summary'][key];lines.append(f"| {name} | {method} | {f(s['precision'])}/{f(s['recall'])}/{f(s['f1'])} | {s['fp']} / {s['fn']} |")
        s=r['summary'];dev_target=any(c['precision']>=.95 for c in s['devChoices'])
        lines+=['',f"{name}: dev 선택 threshold={s['selectedThreshold']}, dev precision 0.95 목표 {'충족' if dev_target else '미충족 — 자동 병합용으로 채택하지 않음'}, 후보 recall={f(s['candidateRecall'])}.",
          f"test 전체 {s['testAllPairs']}쌍 중 후보 {s['blockedCandidatePairs']}쌍, 예측 시간 {f(s['testPredictionSeconds'])}초(72개 레코드 전체).",'']
    data=json.loads((ROOT/'linkage-data.json').read_text())['test']
    indistinguishable=sum(bool(a['gold_id']!=b['gold_id'] and a['name_key']==b['name_key'] and a['phone'] and a['phone']==b['phone']) for a,b in itertools.combinations(data,2))
    lines += [f"sparse에서 관측 이름·전화가 완전히 같은 서로 다른 사람의 쌍은 {indistinguishable}개다. 없는 정보를 알고리즘이 복원한다고 가정할 수 없다.",
      '동일 전화번호를 공유하는 게시물의 연결은 가능하지만, 그 관찰을 동일인 병합으로 승격하지 않는다.',
      '여기서는 pair 점수만 평가했다. 연결 요소 clustering 이후의 전체 cluster 오병합은 아직 평가하지 않았다.']
    lines+=['','## 자원','','모든 모델은 CPU FP32·4 threads·batch 1. RSS는 50ms 표본이며 초기 import의 순간 peak를 놓칠 수 있다. 라이브러리·공유 페이지를 포함한 프로세스 RSS이지 GPU 메모리나 서비스 전체 메모리가 아니다.','',
      '| 실행 | 로드/학습 준비 (초) | sampled peak RSS (GiB) | 최소 시스템 여유 (GiB) |', '| --- | --- | --- | --- |']
    for name,r in [('BERT 고정',fixed),('BERT dynamic',dynamic),('BERT 문서 진단',documents),('mREBEL',mrebel),('mREBEL 문서 진단',mrebel_docs),('Splink rich',rich),('Splink sparse',sparse)]:
        if not r:continue
        m=r['meta'];lines.append(f"| {name} | {f(m.get('loadSeconds',m.get('trainingSeconds')))} | {m['sampledPeakRssBytes']/1024**3:.3f} | {m['minimumSystemAvailableBytes']/1024**3:.3f} |")
    lines += ['','## 판단','','- 작은 한국어 분류기로 관계를 잡을 수 있다는 경로는 확인했다. 단, 객체 위치와 학습된 관계 스키마가 필요하며 부정·인용은 보완해야 한다.',
      '- 이름·연락처만으로 안전한 동일인 자동 병합을 보장할 수 없었다. 근거별 연결과 검토 후보로 유지하는 것이 필요하다.',
      '- mREBEL은 대형 대화 LLM 없이 생성형 RE가 가능함을 보였지만 CPU 지연, 관계 스키마·객체 타입·qualifier 문제가 남았다.',
      '- 다음은 실제 게시물의 소량 검수 표본, NER 오류 전파, 도메인 관계 학습, cluster 평가다. ATLOP/DREEAM/CodRED를 실행하거나 학습한 결과로 부르지 않는다.','']
    save(ROOT/'results/summary.json',result);(ROOT/'RESULTS.md').write_text('\n'.join(lines))
    print('Saved RESULTS.md and results/summary.json')

if __name__=='__main__':main()
