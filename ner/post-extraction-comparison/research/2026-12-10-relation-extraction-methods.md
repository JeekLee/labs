# 문서 내·문서 간 관계 추출 방식 조사

검토일: 2026-12-10. 공식 저장소·논문·모델 카드·운영 시스템 문서를 확인한 조사다.
아래 후보의 가중치를 새로 내려받거나 추론하지 않았다. 이전 20문장 실험과 구분한다.
관심 조건은 한국어 게시물, 근거 추적, 로컬 대형 LLM의 상시 운영 회피다.

## 결론과 이전 실험의 범위

LLM 없이 문맥 관계를 추출하는 경로도 충분히 조사·실험할 가치가 있다.
이전 비교는 한국어 지도학습 관계 분류기, 본격적인 문서 수준 RE, 문서 간 객체 해소를 평가하지 않았다.
GLiREL은 공식 예제도 재현하지 못해 유효 기준선을 보류했다. 그 결과로 전용 모델 전반을 배제하지 않는다.

다음 후보는 한국어 인코더 + 객체 쌍 관계 분류기, 문서 수준 ATLOP/DREEAM 설계,
한국어를 명시한 mREBEL, 문서 간 연결을 위한 nomenklatura/Splink다.
여러 도구를 한 번에 통합하기보다 각 단계의 입출력·오류·자원을 따로 검증한다.

## 먼저 구분할 문제

| 문제 | 입력과 결과 | 별도 평가가 필요한 이유 |
| --- | --- | --- |
| 문장 관계 추출 | 문장과 두 객체 → 관계/관계 없음 | 객체 위치가 주어지는 연구 설정과 end-to-end는 다름 |
| 문서 수준 RE | 여러 문장과 객체의 등장 구간 묶음 → 관계·근거 | 대명사, 별칭, 문장 간 근거 결합이 필요 |
| 문서 간 객체 해소 | 출처가 다른 객체 레코드 → 동일 객체 후보/판단 | 같은 이름과 같은 사람을 구분해야 함 |
| 문서 간 관계 추론 | 여러 문서의 증거 경로 → 새로운 관계 후보 | 단순 그래프 통합보다 어려운 별도 연구 문제 |
| 유사 문서 검색 | 문서 벡터 → 관련 문서 후보 | 유사도가 관계 유형이나 동일성을 판정하지 않음 |

문서 내부의 coreference는 여러 표현이 같은 대상을 가리키는지 묶는 작업이다.
문서 간 entity resolution은 출처·식별자·시간·충돌 속성을 함께 다룬다.
앞 단계에서 만들어진 객체 오류를 뒤 단계의 관계 모델 점수와 혼동하지 않는다.

## 방식 1: 형태소·구문·패턴 기반 추출

표현 사전, 정규식, 토큰/구문 패턴으로 객체와 관계를 찾는다.
spaCy는 토큰·의존 구문 관계를 이용하는 Matcher/DependencyMatcher를 제공하고,
초기 규칙 결과를 통계 모델 학습의 출발점으로 쓰는 방법을 설명한다.
[공식 문서](https://spacy.io/usage/rule-based-matching)

EVIDEX 예제는 연락처 형식이나 `X의 연락처는 Y` 같은 제한된 표현이다.
한국어는 형태소 경계와 부정 범위를 별도로 처리해야 한다. 영어 spaCy 예제를 그대로 한국어 지원으로 해석하지 않는다.
Kiwi 형태소 분석만으로 dependency parse나 의미 관계가 자동 생성되는 것도 아니다.
규칙 자체는 가볍지만 파서 모델, 어휘 확장, 유지보수 비용은 남는다. 복잡한 인용·주체 생략에는 유보가 필요하다.

## 방식 2: 한국어 인코더 + 객체 쌍 관계 분류

NER가 먼저 객체를 찾고, 분류기에 문장과 주체/대상 표시를 넣어 고정 관계 또는 no_relation을 예측한다.
PURE는 엔티티 모델과 typed entity marker를 사용하는 관계 모델을 분리하고, 객체 쌍의 배치 추론도 제공한다.
이것은 범용 생성 LLM을 띄우지 않고 관계를 분류하는 설계 레퍼런스다.
[PURE](https://github.com/princeton-nlp/PURE)

한국어 출발점은 KLUE의 RE 데이터·평가·학습 레시피와 한국어 인코더다.
[KLUE](https://github.com/KLUE-benchmark/KLUE), [공식 baseline](https://github.com/KLUE-benchmark/KLUE-baseline)
기본 KLUE-RoBERTa 가중치를 불러왔다고 바로 관계 추출기가 되는 것은 아니다. 관계 head의 학습/체크포인트가 필요하다.
KLUE의 기존 관계를 CONTACT_AT/OFFERS 등의 자체 스키마로 이름만 바꿔 쓸 수도 없다.
고정된 관계와 한국어 도메인 표본을 준비하고, gold 객체와 예측 객체 입력을 나눠 측정한다.

학습 데이터가 필요하지만 상시 추론 모델을 줄일 수 있는 유력 후보다. 문서가 길어지면 후보 객체 쌍이
최대 n(n-1)로 증가하므로 같은 문장/인접 문단/허용 타입 등으로 후보를 제한하고 그 누락률도 평가한다.

## 방식 3: 문서 전체 인코딩 + 근거를 이용한 관계 분류

ATLOP는 문서 수준 RE를 위해 적응적 임계값과 객체 쌍의 문맥 풀링을 사용한다.
공식 전처리는 입력의 vertexSet에 있는 객체별 등장 구간 묶음을 소비한다.
따라서 원시 문서에서 NER와 coreference까지 해결하는 완결된 도구로 취급하지 않는다.
[ATLOP](https://github.com/wzhouad/ATLOP), [전처리 코드](https://github.com/wzhouad/ATLOP/blob/main/prepro.py)

DREEAM은 근거 문장 정보를 감독 신호로 사용해 attention을 유도하고, 근거 추출의 self-training을 제안한다.
관계와 원문 근거를 함께 보고 싶은 EVIDEX에 특히 참고할 만하다.
[DREEAM 저장소](https://github.com/YoumiMa/dreeam), [논문](https://aclanthology.org/2023.eacl-main.145/)

기존 공개 모델을 한국어 게시판용 zero-shot 추출기로 간주하지 않는다. 한국어 인코더·관계 라벨·근거 표기에 맞춘
학습이 필요할 수 있다. attention 가중치도 곧바로 사실의 증명은 아니다.
긴 문서와 모든 객체 쌍을 다루므로 소형 인코더라도 메모리와 지연을 실측해야 한다.
ATLOP README는 Python 3.7/PyTorch 1.7/Transformers 3.4 계열, DREEAM은 Python 3.8/PyTorch 1.11/Transformers 4.14를
테스트 환경으로 적는다. 현재 Python 3.14 실험 환경에 그대로 섞지 않는다.

## 방식 4: 관계 추출 전용 seq2seq 모델

REBEL/mREBEL은 텍스트에서 주체·관계·대상 삼중항을 생성하는 방식이다.
mREBEL 모델 카드에는 한국어 ko를 포함한 18개 언어가 명시돼 있다.
대형 대화 모델을 상시 운영하는 대신 관계 추출 전용 생성 모델을 별도 후보로 평가할 수 있다.
[저장소](https://github.com/Babelscape/rebel), [mREBEL 카드](https://huggingface.co/Babelscape/mrebel-large),
[언어 metadata](https://huggingface.co/Babelscape/mrebel-large/blob/main/README.md)

현재 공개 metadata의 mREBEL-large 파라미터는 약 6.11억이다. FP32 가중치만 약 2.44GB(십진)이며,
활성값·생성 캐시·토크나이저·런타임은 별도다. CPU 처리량이나 총 메모리를 이 수치로 보장하지 않는다.
이 정보와 revision은 [확인한 metadata](model-metadata-2026-12-10.json)에 저장했다.

한국어가 목록에 있다는 것과 게시판 은어·전화번호·자체 관계 스키마를 잘 처리한다는 것은 다르다.
생성된 객체 표면형을 원문 위치에 정렬해야 하고 부정·인용·근거 추적을 별도로 검증해야 한다.
모델 카드의 CC BY-NC-SA 4.0 조건도 적용 범위를 검토해야 한다.
카드의 예전 translation pipeline 예시는 Transformers 5에서 지원되지 않는다는 안내가 있으므로,
공식 제시의 직접 AutoModelForSeq2SeqLM 로딩 경로를 기준으로 재현한다.

## 방식 5: 문서별 추출 후 동일 객체를 찾아 그래프 통합

실제 운영 레퍼런스는 OpenSanctions다. FollowTheMoney 모델로 객체·관계를 표현하고,
여러 출처의 레코드를 nomenklatura에서 후보 검색·매칭·판단·통합한다.
이것은 자유 문장 관계 추출 모델 하나의 기능이 아니라 데이터 통합 파이프라인이다.
[데이터 모델](https://www.opensanctions.org/reference/), [nomenklatura](https://nomenklatura.followthemoney.tech/)

문서화된 enrichment 흐름은 매칭 후보를 만들고, 확인/거절을 거쳐, 확인된 객체의 외부 정보를 가져온다.
이름·생년월일·등록번호 등 속성을 비교하고 불확실한 후보를 검토한다.
[운영 문서](https://www.opensanctions.org/docs/enrichment/)

범용 레코드 매칭 후보로 Splink도 있다. 고유 식별자가 없는 레코드의 확률적 연결과 중복 제거를 제공하고
DuckDB 등의 SQL 실행기를 쓴다. 자체가 자연어 관계 추출기는 아니며 먼저 구조화된 속성이 필요하다.
[Splink](https://moj-analytical-services.github.io/splink/index.html)

EVIDEX에는 출처별 계정 ID, 정규화한 번호/URL, 원문 구절과 관찰 시각을 가진 레코드를 입력으로 삼을 수 있다.
같은 전화번호 값은 연결할 수 있어도 소유자·작성자가 같다고 바로 병합하지 않는다.
이름 유사도, 공용 번호, 재사용 번호, 상충하는 속성을 포함해 pair precision/recall과 오병합을 별도 평가한다.
단순 연결 요소 clustering은 한 번의 오연결을 큰 병합으로 전파할 수 있으므로 검토·취소 이력이 필요하다.

## 방식 6: 여러 문서를 함께 읽는 cross-document RE

CodRED는 문서 검색과 여러 문서의 증거 경로를 이용한 multi-hop 관계 추론을 평가한다.
저장소는 reasoning text path 감독 정보와 관계 없는 hard NA 사례를 설명한다.
[CodRED](https://github.com/thunlp/CodRED)

이것은 동일 객체를 매칭해 두 그래프를 붙이는 작업보다 범위가 크다.
공통 객체를 경유해 관련 문서를 찾고, 관계에 실제로 필요한 문장들을 선택한 뒤 대상 객체 쌍의 관계를 판단한다.
임의의 두 관계를 이어 붙인다고 새 관계가 성립하는 것은 아니다.
예를 들어 A의 소속이 B이고 B의 소재지가 C라고 해서 A가 C에 있다고 확정할 수 없다.
탐색 경로, 모델 추론 후보, 원문에서 직접 관찰한 사실을 구분해야 한다.

CodRED 공개 baseline은 분산 GPU 학습 예제를 제공한다. LLM을 쓰지 않는다고 저비용 운영을 보장하지 않는다.
한국어 수집 데이터의 객체 연결이 먼저 검증돼야 하고, 초기 실험 우선순위는 뒤로 둔다.

## 학습 라벨 비용을 줄이는 보조 방법

Snorkel은 규칙/휴리스틱 labeling function 등 약한 신호를 결합해 학습 데이터를 만드는 도구다.
그 결과로 작은 분류기를 학습하는 방향을 검토할 수 있다. 자체가 한국어 RE 완성 모델은 아니다.
[Snorkel](https://github.com/snorkel-team/snorkel)
규칙 또는 선택적 LLM 라벨링은 offline 학습에만 쓰고 추론에서는 작은 모델을 사용하는 설계도 가능하다.
이 경우에도 별도의 사람 검수 평가셋과 라벨 오류·비용 측정은 필요하다.

## 다음 실험 제안

| 순서 | 실험 | 먼저 확인할 것 | 평가 |
| --- | --- | --- | --- |
| 1 | 한국어 인코더 + 관계 분류기 | 공식 한국어 RE 기준선 재현, 학습된 head 존재 여부, 관계 스키마 일치 | gold/예측 객체 각각의 관계 P/R/F1, no_relation, 부정·인용 |
| 2 | 문서 간 객체 연결 | CPU 규칙 기준선 후 nomenklatura 또는 Splink 중 하나 비교 | 후보 recall, pair precision, 오병합·취소, 시간·메모리 |
| 3 | mREBEL | 공식 예제, ko 입력, 생성 토큰 파서, 원문 정렬, 이용 조건 | 삼중항 exact match와 근거·qualifier 지원, 실제 CPU 지연 |
| 4 | ATLOP/DREEAM 설계 | 공식 DocRE 재현과 vertexSet 입력 계약 | oracle/예측 객체 cluster 별 관계·근거 점수 |
| 5 | CodRED식 문서 간 추론 | 올바른 문서 retrieval와 객체 linking | retrieval recall, gold path/실제 path 분리 점수 |

이 순서는 연구 우선순위 제안이며 구현 채택 결정이 아니다. 1과 2는 서로 다른 문제로 독립 실험한다.
상시 GPU/LLM을 요구하지 않는 CPU 기준선을 먼저 측정하고, 필요할 때만 학습 또는 GPU 실행을 추가한다.

## 이전 평가에서 보완할 점

- 이전 20문장은 smoke 전용으로 보존한다. 이 표본을 반복 튜닝한 점수를 새 일반화 성능처럼 제시하지 않는다.
- 같은 문장, 문서의 여러 문장, 여러 문서의 연결을 분리한 평가셋을 만든다.
- 위치가 주어진 객체, 예측 객체, 객체 cluster가 주어진 경우를 나눠 오류 전파를 측정한다.
- 부정/질문/인용/가정/시간 변화/동명이인/반복 표면형과 관계 없음 사례를 포함한다.
- 계약 위반 원시 응답 지표와 검증 후 지표를 각각 낸다. 전체 응답 거절로 FP가 사라지는 효과를 구분한다.
- 모델 준비 시간, warm inference p50/p95, peak RSS, batch size, CPU thread, 관계 후보 쌍 수를 기록한다.
- 공개 벤치마크 점수를 서로 다른 입력 조건의 EVIDEX 점수와 직접 비교하지 않는다.
- 연구 저장소의 오래된 환경, 코드·가중치 이용 조건, 원문 근거 제공 여부를 재현 전에 확인한다.
