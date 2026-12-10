# 합성 한국어 게시물 추출 비교 결과

2026-12-10. 합성 20문장 smoke 실행. 독립 검수·학습·튜닝 없이 실행했으며 운영 성능 추정치가 아니다.

| 비교군 | 완료/전체 | 오류 | 객체 P/R/F1 | 전체 관계 P/R/F1 | 직접 긍정 관계 F1 | 입력당 중앙 시간 |
| --- | --- | --- | --- | --- | --- | --- |
| pipeline (진단 필요) | 20/20 | 0 | 0.273/0.261/0.267 | 0.000/0.000/0.000 | 0.000 | 11.85s |
| joint | 20/20 | 0 | 0.809/0.826/0.817 | 0.435/0.500/0.465 | 0.625 | 4.15s |
| llm | 20/20 | 1 | 1.000/0.891/0.943 | 0.895/0.850/0.872 | 0.966 | 5.52s |

GLiREL은 공식 영어 예제의 높은 score도 재현하지 못했다. 한국어 0점으로 모델 능력을 비교하지 않고 유효 기준선 판정을 보류한다. 상세 진단은 INTERPRETATION.md와 results/glirel-official-control.json을 본다.

전용 모델은 CPU·FP32·4 threads, LLM은 기존 GPU 서비스다. 로드 시간과 다운로드는 표의 시간에서 제외했다.
GLiREL pipeline 시간에는 예측 Mention과 gold Mention의 관계 추론 두 번이 포함된다. 속도 순위로 해석하지 않는다.
전체 관계는 polarity/attribution까지 정확 일치해야 한다. 전용 모델의 기본 출력은 affirmed/author로 매핑했다.
직접 긍정 관계 점수는 해당 정답만 있는 문장 부분집합이며, 부정·인용 지원 차이를 분리하기 위한 보조 지표다.
오류/누락 입력도 정답 분모에 남긴다. 명시된 관계가 없는 질문·동시등장 사례의 오탐은 전체 FP에 포함한다.

점수는 계약 검증을 통과한 출력 기준이다. 실패 입력은 빈 출력으로 채점한다. 따라서 LLM 객체 precision 1.0은 원시 응답 전체의 정확도를 뜻하지 않는다. 실패 응답에는 PHONE 오추출도 있다.

## 조건별 기록

### pipeline

- 정답과 정확히 일치하지 않는 긍정·작성자 관계 출력: 0건 (현재 정답 기준).
- Gold Mention 입력의 관계 P/R/F1: 0.000/0.000/0.000. NER 오류를 제외한 보조 결과.
- 관계 오류 표본: offer, org_offer, contact, affiliation, location, person_location, multi_offer, two_contacts, negated_affiliation, negated_offer, negated_contact, quoted, uncertain, emoji, newline, distractor, instruction.

### joint

- 정답과 정확히 일치하지 않는 긍정·작성자 관계 출력: 13건 (현재 정답 기준).
- 관계 오류 표본: affiliation, location, multi_offer, two_contacts, negated_affiliation, negated_offer, negated_contact, quoted, uncertain, question, distractor.

### llm

- 정답과 정확히 일치하지 않는 긍정·작성자 관계 출력: 0건 (현재 정답 기준).
- 관계 오류 표본: negated_contact, uncertain, missing_subject, instruction.

## 원시 기록과 한계

- `results/<arm>.jsonl`: 원시 응답, 정규화 출력, 항목별 시간과 예외.
- `results/<arm>.meta.json`: 실행 코드/데이터 hash, 패키지, 체크포인트 revision과 로드 시간.
- `results/summary.json`: TP/FP/FN과 표본별 누락·추가 관계.
- LLM 별칭은 qwen3-30b-a3b, 실제 mount는 Qwen3-30B-A3B-Instruct-2507이다. 로컬 다운로드 metadata의 revision은 llm.meta.json/llm-weight-provenance.json에 기록했다. 가중치 전체를 재해시하지는 않았다.
- LLM은 정확 표면형을 원문에 매핑한다. 반복 표면형은 거부하도록 했지만 이번 표본에는 없다.
- GLiNER NER에는 기본 분할기를, GLiREL·JointIE에는 기존 한국어 Kiwi 분할기를 쓴다. 모델 구조만 통제한 비교가 아니다.
- 합성 정답은 실험 작성자가 표기했다. 실제 게시판, 계정 연결, 임베딩과 조사 성능을 평가하지 않았다.
- 모델별 지원 범위와 점수가 다르므로 고정 threshold 0.5는 보정된 공통 확률이 아니다.
- pipeline은 타입이 맞지 않는 원시 관계를 필터링하고 JointIE는 타입 제약으로 디코딩한다. LLM은 위반 시 전체 입력을 실패 처리한다. 어댑터를 포함한 비교이며 순수 모델 비교가 아니다.
- JointIE 객체 설명은 named entity 중심, LLM은 일반 상품명도 명시적으로 허용한다. 프롬프트 문구는 완전히 통제하지 않았다.
- 불일치 긍정 관계 수는 계약을 통과한 출력 기준이다. LLM 검증 실패의 원시 오생성은 별도 오류에 보존된다.
- 별도 개발셋에서 임계값을 선택하고 독립 실제 게시물 평가셋으로 후속 검증해야 한다.
