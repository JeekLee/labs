# GLiNER2 Lab

[GLiNER2](https://github.com/fastino-ai/GLiNER2)(GLiNER2.5 체크포인트)의 개념과 사용법을 정리하고, 한국어 엔티티·관계 추출을 실험·학습하여 같은 스키마의 LLM 추출과 비교하는 노트북 모음이다.

## 구성

| 파일 | 내용 |
|---|---|
| [개념과 동작 구조](notebooks/00_gliner2_overview.ipynb) | 추출 방식, 아키텍처 계보(GLiNER → GLiNER2 → GLiNER2.5), 스키마, 단어 분할, threshold, JointIE, 학습을 설명한다. |
| [기본 사용법](notebooks/01_basic_usage.ipynb) | 한국어 문장으로 엔티티·분류·구조화 레코드·관계 추출과 JointIE를 실행한다. |
| [한국어 미세조정](notebooks/02_korean_fine_tuning.ipynb) | KLUE-NER로 LoRA 어댑터를 학습하고 학습 전후 성능을 비교한다. |
| [언어와 체크포인트](experiments/01_language_and_checkpoint.ipynb) | 한국어·영어 문장 쌍으로 GLiNER base/multi 체크포인트와 LLM 추출을 비교하고, 조사·표기 프로브로 오류 원인을 분리한다. |
| [단어 분할기](experiments/02_korean_word_splitter.ipynb) | GLiNER 단어 분할기(공백·문자·형태소)별 한국어 엔티티·관계 추출을 참고 정답과 LLM 기준으로 비교한다. |
| [LLM 증류](experiments/03_llm_distillation.ipynb) | 같은 KLUE 문장에 `gpt-5.4-mini`가 단 정답으로 LoRA 어댑터를 학습하고, 사람 정답으로 학습한 어댑터와 성능·비용을 비교한다. |
| [도메인 온톨로지 SFT](experiments/04_security_audit_sft.ipynb) | 가상의 군부대 보안 감사 온톨로지(엔티티·관계·관리대장 기록·사건 레코드)로 GLiNER2를 SFT하고 정답지 대비 추출 성능을 측정한다. v2의 로컬 GB10 학습·평가 결과와 이름·열 변형별 점수, 선택형 실패를 정리한다. |
| [스키마](config/ontology.py) | 두 추출기가 공유하는 POLE+O 엔티티·관계 타입을 정의한다. |
| [추출기](config/extractors.py) | GLiNER2 JointIE 추출기, OpenAI 구조화 출력 추출기, Kiwi 형태소 분할기를 제공한다. |
| [KLUE 데이터](config/klue.py), [선생님 라벨러](config/teacher.py) | KLUE-NER 변환·정확 일치 채점·오류 분류와, 증류 실험의 `gpt-5.4-mini` 라벨러를 제공한다. |

`notebooks/`는 개념과 사용법을 순서대로 따라가는 설명형 노트북이고, `experiments/`는 조건을 통제한 비교 실험이다. 실험 결과는 `experiments/results/`의 JSON 파일에 저장되며, 두 폴더 모두 마크다운 셀에 실행 결과의 수치와 해석을 함께 기록한다.

## 실행 환경

- Python 3.14 이상 및 `uv`
- OpenAI API 키 (실험 노트북의 LLM 기준선에만 필요)
- Jupyter 노트북을 지원하는 편집기

## 실행 방법

프로젝트 루트에서 의존성을 설치하고 환경변수 파일을 준비한다.

```bash
uv sync --locked
cp .env.example .env
```

`.env`에 OpenAI API 키와 LLM 모델 이름을 입력한다. 편집기에서 프로젝트 루트를 열고 `.venv`의 Python을 노트북 커널로 선택한다. `notebooks/`의 노트북은 프로젝트 루트가 Python 모듈 검색 경로에 포함되어야 `config.extractors`를 가져올 수 있고, 학습 결과도 프로젝트 루트 기준 경로(`outputs/`)에 저장한다. 노트북의 작업 디렉터리를 프로젝트 루트로 설정한다(예: VS Code의 `jupyter.notebookFileRoot`를 `${workspaceFolder}`로 지정).

`notebooks/`는 `00` → `01` → `02` 순서로 읽는다. `01`과 `02`는 첫 실행 시 GLiNER 체크포인트를, `02`는 KLUE-NER 데이터를 Hugging Face에서 내려받는다. `02`는 학습과 평가를 포함해 CPU 기준 약 10분이 걸리며, 학습한 어댑터는 `outputs/`에 저장되고 저장소에는 포함하지 않는다.

`experiments/`의 노트북은 기본적으로 저장된 결과 파일을 불러와 분석만 수행한다(`RUN_EXPERIMENT = False`). `True`로 바꾸면 GLiNER 체크포인트를 내려받고 LLM API를 호출하여 결과 파일을 덮어쓴다. 기본 추출 실험은 CPU에서 실행하며, `04`의 로컬 실행은 아래 GPU 설정을 따른다.

`03`의 실험은 노트북이 아니라 스크립트로 실행한다. `notebooks/02`에서 학습한 KLUE 어댑터(`outputs/klue_ner_lora/final`)가 먼저 있어야 하며, 라벨링 API 비용은 약 1.3달러, 전체 실행은 CPU 기준 약 20분이다. 단계별 결과는 `outputs/distill/`에 저장되어 중단 후 이어서 실행할 수 있다.

```bash
uv run python scripts/run_llm_distillation.py --price-input 0.75 --price-output 4.5 \
    --price-source https://developers.openai.com/api/docs/pricing
```

`04`도 스크립트로 실행한다(외부 API 없음). 로컬 NVIDIA GB10에서는 CUDA BF16 학습·FP32 평가를 사용한다. CPU 1~2시간은 이전 예상이며, 실제 소요 시간은 스모크 처리량으로 추정한다. 온톨로지는 `config/domains/military-security-audit.yaml`, 관리대장 서식 정의는 `experiments/data/security_audit/forms/`에 있다. 가상 데이터는 `experiments/data/security_audit/`에 있으며, 문서는 Markdown(`documents/<split>/<doc_id>.md`), 정답은 JSON(`labels/<split>/<doc_id>.json`)으로 분리되어 있다. 1차 시험 실행(v1)의 데이터와 결과는 커밋 `9f18cde`에 남아 있다.

```bash
uv run python scripts/security_audit/make_scenarios.py      # 시나리오 생성 (학습 45, 평가 15)
uv run python scripts/security_audit/render_ledgers.py      # 관리대장 Markdown + 정답 JSON
uv run python scripts/security_audit/import_written.py <writer JSONL>   # 서술 문서 가져오기
uv run python scripts/security_audit/validate_docs.py       # 문서·정답 검증
uv run python scripts/security_audit/run_sft.py --device cuda --bf16 --cpu-threads 4 \
    --run-dir outputs/security_audit_gb10_v2 --stage all     # GPU 학습과 평가
# 중단된 평가 재개 (같은 데이터·설정·코드의 완료 학습 필요)
uv run python scripts/security_audit/run_sft.py --device cuda --bf16 --cpu-threads 4 \
    --run-dir outputs/security_audit_gb10_v2 --stage evaluate --resume
```

`04`의 예측은 run 폴더의 `predictions/`에 항목별로 저장되고, `progress.json`·`resources.jsonl`에 단계와 자원 사용량을 기록한다. 결과는 run 폴더의 `result.json`에 먼저 저장하며 전체 평가 완료 후 확정 결과를 `experiments/results/`에 반영한다. `--limit-scenarios 3 --max-steps 4`로 각 분할 최대 3개 시나리오의 스모크를 별도 run 폴더에서 실행할 수 있다.

등급 표기 `Ⅰ급/Ⅱ급/Ⅲ급`은 체크포인트 토크나이저에서 같은 `[UNK]` 토큰열로 충돌한다. `config/security_audit/normalization.py`는 등급 패턴만 ASCII로 정규화하고 원문 문자 위치를 매핑한다. 일반 필드·관계 표면형은 원문 위치에서 복원하며, 선택형은 온톨로지의 표기로 되돌린다. 전체 NFKC나 토크나이저 교체는 하지 않는다. 원래 점수는 유지하고 사후 진단·정규화 적용 평가는 별도 파일로 저장한다.

```bash
# 기존 어댑터를 재학습 없이 정규화 경로로 평가
uv run python scripts/security_audit/evaluate_grade_normalization.py \
    --source-run outputs/security_audit_gb10_v2 \
    --run-dir outputs/security_audit_grade_normalized
# 향후 별도 신규 학습에서 본문·정답·선택지를 함께 정규화하려면
# run_sft.py에 --normalize-grades를 추가하고 새로운 --run-dir을 사용한다.
```

정규화 후 재평가도 동일 eval을 이용한 사후 검증이다. 별도로 작성한 3개 등급 예시는 스모크 용도이며, 독립된 실제 문서 벤치마크를 대체하지 않는다.

관계·역할 혼동을 줄이는 첫 보강 실험은 `scripts/security_audit/run_contrastive_roles.py`로 실행한다. JointIE와 설치 라이브러리는 변경하지 않는다. 기존 데이터에 대비 문장 128개를 추가한 군과 기존 데이터만 사용한 군을 각각 578단계 학습하고, 같은 정규화 추론 경로로 평가한다. 정합성을 확인한 대비 문장은 `experiments/data/security_audit/contrastive_roles_v2.json`에 고정되며 별도 이름·부정 표현의 진단 64문장을 포함한다. 원본 평가 정답과 애매한 23건은 바꾸지 않는다. 실험 결과 관계 F1은 대조군0.742·보강군0.744로 기존 어댑터0.762를 넘지 못해 기존 모델을 유지했다. 상세 결과는 `experiments/results/security_audit_contrastive_roles.json`과 04 노트북에 있다. 기본 실행·어댑터·예측은 `outputs/security_audit_contrastive_v2/`에 별도 저장한다. 초기 데이터(v1)의 관계64개 정렬 실패 실행은 `outputs/security_audit_contrastive/`에 보존하며, `--legacy-unaligned`는 해당 실행 재현용이다.

```bash
uv run python scripts/security_audit/run_contrastive_roles.py --aligned-units
```

빈 `relations=[]` 예시는 해당 관계 쿼리를 만들지 않으므로, 대비 문단 안에 정답 관계와 다른 인물·대상을 함께 넣어 기존 pair loss의 음성 조합을 활용한다. 후보 생성 단계에서 모든 의도한 음성 쌍이 매번 선택되는 것은 아니다. 새 진단 세트의 정답 관계 재현율도 같이 확인해야 한다.

순수 로직(KLUE 변환·채점, 선생님 라벨러, 온톨로지 로더, 표시 형식 검증, 데이터 변환·채점)의 테스트는 `uv run --with pytest python -m pytest tests`로 실행한다.

## 배경

이 실험은 [Neo4j Agent Memory Lab](../../neo4j/agent-memory/)에서 SDK의 GLiNER+LLM 추출 파이프라인이 한국어 대화에서 `GCP에서`, `오라클(PERSON)` 같은 엔티티를 저장하는 현상을 관찰한 데서 시작했다. 여기서는 SDK 없이 `gliner2`를 직접 호출하여 원인을 분석한다. SDK 통합 관점의 결과(병합·해소·관계 연결)는 agent-memory의 [Hybrid와 LLM-only 비교](../../neo4j/agent-memory/experiments/01_entity_extraction_hybrid_vs_llm.ipynb)에 있다.

## 참고 자료

- [GLiNER2](https://github.com/fastino-ai/GLiNER2)
- [fastino/gliner2.5-base-v1](https://huggingface.co/fastino/gliner2.5-base-v1), [fastino/gliner2.5-multi-v1](https://huggingface.co/fastino/gliner2.5-multi-v1)
- [Introducing GLiNER2.5](https://fastino.ai/blog/gliner2-5-span-free-information-extraction)
- [Kiwi 한국어 형태소 분석기](https://github.com/bab2min/kiwipiepy)
- [KLUE: Korean Language Understanding Evaluation](https://klue-benchmark.com/) (KLUE-NER, CC BY-SA 4.0)
- [taeminlee/gliner_ko](https://huggingface.co/taeminlee/gliner_ko): mecab 형태소 분석을 사용하는 한국어 GLiNER(v1) 모델
