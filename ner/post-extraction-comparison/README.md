# 한국어 게시물 객체·관계 추출 비교

EVIDEX 설계의 추출 후보를 비교하는 독립 실험. 기존 ner-gliner2 코드·가중치·결과를 수정하지 않는다.
진행일: 2026-12-10. 학습 없이 합성 데이터로 실행하는 smoke 비교이며 실제 게시판 벤치마크가 아니다.

## 비교군

- pipeline: GLiNER 다국어 NER + GLiREL 관계 추출.
- joint: 캐시된 GLiNER2.5 multi + JointIE, 기존 Kiwi 단어 분할기.
- llm: 로컬 vLLM Qwen3-30B-A3B, JSON Schema 제약 출력, temperature 0.

실험 범위는 PERSON/ORGANIZATION/LOCATION/PRODUCT/PHONE 객체와 OFFERS/CONTACT_AT/
AFFILIATED_WITH/LOCATED_IN 관계다. Account는 사이트 메타데이터가 없어서 제외한다.
이름·전화번호는 모두 합성 문맥이다. 외부 API로 표본을 보내지 않는다.

## 실행

Python 환경은 기존 `../ner-gliner2/.venv`의 site-packages를 `.pth`로 읽는 실험 전용 환경이다.
기존 환경은 수정하지 않았다. 새 머신에서는 아래 환경 정보를 참고해 별도 설치가 필요하다.

```bash
cd /home/jeek_lee/work/personal/labs/ner/post-extraction-comparison
bash setup.sh
.venv/bin/python dataset.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run.py joint
HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python run.py pipeline
LLM_BASE_URL=http://<local-vllm>:8000/v1 .venv/bin/python run.py llm
.venv/bin/python report.py
.venv/bin/python verify.py
# 필요 시 별도 영어 진단 (기존 결과가 있으면 덮어쓰지 않음)
HF_HUB_OFFLINE=1 .venv/bin/python sanity.py
HF_HUB_OFFLINE=1 .venv/bin/python official_control.py
```

LLM_BASE_URL은 로컬 vLLM 주소로 지정한다. API 키가 필요하면 LLM_API_KEY를 환경에서 읽는다.
기본 LLM_MODEL은 qwen3-30b-a3b다. 실행 중인 모델과 다른 서비스는 중지/변경하지 않는다.
pipeline/joint는 CPU·FP32, thread 4, batch 1, threshold 0.5로 비교한다.
LLM은 이미 GPU에 올라간 서비스이므로 latency를 같은 하드웨어 비교로 해석하면 안 된다.

## 데이터와 측정

`dataset.py`가 명시적으로 표기한 합성 사례를 `dataset.json`으로 고정한다.
독립 사람이 검수한 평가셋은 아니다. 모든 표본을 실행하며 임계값·프롬프트 튜닝은 하지 않는다.
객체는 type+문자 범위 정확 일치, 관계는 양 끝 type+문자 범위+predicate+polarity+attribution으로 채점한다.
모델의 직접 출력도 `results/<arm>.jsonl`의 raw에 보존한다.

전용 모델의 기본 관계 출력에는 부정·인용 필드가 없으므로 affirmed/author로 명시적으로 매핑한다.
이것은 모델이 부정·인용을 이해했다는 뜻이 아니다. 양성 문장만의 관계 점수와 전체 점수를 함께 낸다.
증거는 이번 smoke에서 전체 입력 문장으로 잡으며 문자 일치만 검증한다. 의미적 근거 검증 점수는 아니다.
객체 연결, 임베딩, 원본 채증, 정규화 정확도는 이번 실험에서 측정하지 않는다.
GLiREL은 예측 Mention과 gold Mention 입력을 따로 실행해 NER 오류 전파를 분리한다.

각 조건은 입력/코드 hash, 패키지 버전, 모델 revision, 개별 시간·오류·출력을 기록한다.
완료 결과 파일이 있으면 실수로 덮어쓰지 않는다. 재실행은 새 이름으로 보관하거나 명시적으로 파일을 옮긴다.

## 참고

- [GLiNER](https://github.com/urchade/GLiNER)
- [GLiREL](https://github.com/jackboyla/GLiREL): README의 CC BY-NC-SA 4.0 표기를 확인. 실험과 제품 도입 결정은 별개다.
- [GLiNER2 JointIE](https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/15-joint_ie.md)
- [기존 한국어 실험](../ner-gliner2/README.md)

진행 기록: [PROGRESS.md](PROGRESS.md). 요약 결과: [RESULTS.md](RESULTS.md).
[해석과 다음 단계](INTERPRETATION.md), [구현 담당자 전달 사항](HANDOFF.md).

## 추가 조사

[문서 내·문서 간 관계 추출 방식 조사](research/2026-12-10-relation-extraction-methods.md):
한국어 관계 분류기, ATLOP/DREEAM, mREBEL, OpenSanctions/nomenklatura, Splink, CodRED를
문제 범위·운영 자원·학습 요구사항에 따라 비교한다. 모델 실행 결과가 아닌 문헌/공식 문서 조사다.
