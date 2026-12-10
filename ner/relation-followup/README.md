# LLM 상시 운영 없는 관계 추출·문서 연결 후속 실험

EVIDEX용 연구 실험. [사전 계획과 출처](PLAN.md), [진행 기록](PROGRESS.md), [결과](RESULTS.md).
실험 모델은 코드에 revision을 고정했다. 원시 결과는 results/에 저장한다.
실행 로그, 공개 benchmark 원문 cache, 가중치와 가상환경은 커밋 대상에서 제외한다.
기존 실험 파일과 다른 작업자의 변경은 수정하지 않는다.

## 실험 조건

- 한국어 RE: ainize/klue-bert-base-re. 모델 카드/학습 노트북의 subj/obj 마커와 라벨 순서를 따른다.
  객체 위치가 주어지는 분류 실험이다. NER·객체 해소를 포함한 end-to-end 추출 성능이 아니다.
- 문서 간 연결: Splink 5 + DuckDB 2, 합성 80/24/24명 train/dev/test, 인물별 출처 3개.
  동일 이름·공용 연락처와 일부 결측·표기 변형을 포함한다. rich와 name+phone 조건을 분리한다.
- mREBEL: 한국어를 지원 언어로 명시한 관계 추출 전용 seq2seq 모델. 원문에서 자유 추출하며
  predeclared 3개 관계와 요청 객체 쌍에 대해서만 보조 점수를 낸다. BERT와 입력 조건이 다르다.
- 모델은 CPU FP32, batch 1, 4 threads. 기존 GPU 서비스는 사용하지 않는다.

## 재현

기존 `../ner-gliner2/.venv`를 재사용하는 로컬 실험 환경이다. 독립 설치의 완전한 lockfile은 아니다.
기본 환경은 Python 3.14.4/torch 2.15.0/transformers 5.22.2이며 실제 환경은 결과 meta에 기록한다.
모델 로드는 순차 실행한다. 새로운 실행은 기존 결과 파일을 덮어쓰지 않는다.

```bash
cd /home/jeek_lee/work/personal/labs/ner/relation-followup
bash setup.sh
.venv/bin/python prepare_data.py
.venv/bin/python probes.py
.venv/bin/python linkage_data.py
HF_HUB_DISABLE_XET=1 .venv/bin/python prepare.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run_korean_re.py
.venv/bin/python run_linkage.py
.venv/bin/python run_linkage.py --sparse
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run_mrebel.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run_korean_re.py --dynamic-padding
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run_korean_re.py --documents --dynamic-padding
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run_mrebel.py --documents
.venv/bin/python verify.py
.venv/bin/python report.py
```

공개 KLUE dev 표본은 체크포인트 개발에 사용됐을 가능성이 있어 독립 검증 점수로 부르지 않는다.
원문을 재배포하지 않고 선택 guid/index와 입력 hash를 저장한다. 다운로드 출처/commit은 benchmark-inputs.json에 기록한다.
KLUE 관계 목록에 없는 판매/전화번호 관계를 다른 라벨로 임의 매핑하지 않는다.
합성 probe의 no_relation은 부정/질문을 긍정 사실로 채택하지 않는 용도로 정의했다.
기존 KLUE 모델은 polarity/attribution/time 필드를 직접 출력하지 않는다.

RSS는 50ms 간격으로 해당 프로세스를 샘플링한 값이며 USS나 GPU 메모리가 아니다.
모델 초기 로딩/공식 예제 warm-up과 입력별 warm latency를 분리한다.
고정 padding과 dynamic padding의 실제 토큰 길이 차이에 따라 비용이 달라진다.
BERT 시간은 객체 쌍당, mREBEL은 문서당이다. 그 수치를 같은 단위의 처리량처럼 비교하지 않는다.

연구용 공개 체크포인트의 코드/가중치 이용 조건은 제품 채택 전에 별도로 확인한다.
mREBEL 카드에는 CC BY-NC-SA 4.0이 표기돼 있고, ainize 모델 카드의 가중치 이용 조건은 미확인이다.
