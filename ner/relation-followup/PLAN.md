# 후속 실험 계획 — 2026-12-10

대형 로컬 LLM의 상시 운영 없이 가능한 경로를 실험한다. 기존 20문장 smoke는 변경하지 않는다.
새 학습이나 GPU 점유 없이 CPU·4 threads·batch 1을 기본으로 한다. 외부 유료 API는 사용하지 않는다.

## 조건

1. ainize/klue-bert-base-re: 한국어 RE 미세조정 가중치. 공개 카드의 subj/obj 마커와 128 token padding을 따른다.
   공개 KLUE dev 120개 무작위 표본(seed 20261210)으로 정상 동작을 확인하고, 새로운 도메인 probe를 분리한다.
   공개 체크포인트가 dev를 학습/선택에 어떻게 썼는지는 불명확하므로 독립 benchmark 성능으로 주장하지 않는다.
   객체 위치가 주어지는 oracle RE 조건이다. NER와 동일 객체 해소는 포함하지 않는다.
2. Splink + DuckDB: 합성 구조화 인물 레코드의 문서 간 동일 객체 연결. 정확 일치 규칙과 확률적 연결을 비교한다.
   매칭 모델은 train split에서만 학습, threshold는 dev에서만 선택, test를 별도로 평가한다.
   같은 번호의 반복 등장과 동일인을 구분하는 hard negatives를 포함한다.
3. mREBEL-large: 공식 영어 예제와 한국어 probe, 일부 영어 대응 문장. greedy, max_new_tokens=96.
   한국어 지원 목록과 실제 결과는 별개다. 관계 사전이 KLUE/EVIDEX와 다르므로 원시 삼중항과 제한된 사전 매핑을 함께 기록한다.

## 자원/검증

각 작업은 입력·코드 hash, 모델 revision, 패키지 버전, 로딩 시간, 입력별 latency, peak RSS와 시스템 여유 메모리를 저장한다.
사용 가능 메모리 8GiB 미만이면 다음 모델 작업을 중단하며 다른 프로세스는 종료하지 않는다.
원시 결과를 검토한 후 평가 정답이나 매핑을 고쳐 성능을 끌어올리지 않는다. 수정이 필요하면 새 버전으로 기록한다.
실패와 잘린 출력을 제외해 분모를 줄이지 않는다. CPU 결과를 이전 GPU Qwen과 속도 순위로 비교하지 않는다.

ATLOP/DREEAM과 CodRED는 이번 단계에서 새로 학습하지 않는다. 한국어 관계 기준선과 문서 간 객체 연결의
입력 계약을 먼저 확인하고, 이후 단계에서 공개 예제 재현과 한국어 학습 필요량을 판단한다.
이 실험은 실제 게시판 성능 검증을 대체하지 않는다.

## 실행 중 추가한 진단 (본 평가 정답 변경 없음)

- Splink 이름+전화번호 조건: 생년월일/도시 정보를 모든 split에서 제거해 관측 정보 부족을 확인한다.
- 한국어 BERT dynamic padding: 동일 체크포인트/입력/마커를 유지하고 padding만 줄여 CPU 비용과 예측 일치를 비교한다.
- 단문 probe 이후 설계한 5개 복수문장 문서: 인물/회사가 첫 문장에 등장하고 실제 관계는 대명사를 사용하는
  다음 문장에 나온다. 이들은 새 독립 benchmark가 아닌 오류 진단용 예제다. ATLOP/DREEAM 자체를 실행한 결과로 부르지 않는다.

## 출처

- https://huggingface.co/ainize/klue-bert-base-re
- https://github.com/ainize-team/klue-re-workspace
- https://github.com/KLUE-benchmark/KLUE
- https://moj-analytical-services.github.io/splink/
- https://huggingface.co/Babelscape/mrebel-large
