# 진행 기록

## 2026-12-10: 준비

- labs의 기존 미커밋 변경을 확인. 새 디렉터리만 사용한다.
- 기존 gliner2 2.1.0 / torch 2.15.0 / Python 3.14.4 환경과 다국어 모델 캐시 확인.
- vLLM의 qwen3-30b-a3b 모델 목록 확인. 외부 유료 API 없이 로컬 모델을 비교한다.
- 새 venv에서 기존 site-packages를 읽고 GLiNER/GLiREL을 추가한다. 기존 venv는 변경하지 않는다.
- 추출 비교와 객체 동일성 판단은 분리한다. 이번 실험은 추출만 다룬다.
- 실행 결과와 오류는 JSONL, 환경/해시는 meta JSON에 기록한다.

## 첫 추론

- JointIE 20/20 완료, 계약 검증 오류 0. 조직명 `한빛상사`를 `한빛`으로 자르는 경계 오류와 부정·인용 오탐 확인.
- 로컬 Qwen3 20/20 응답 완료, 계약 검증 실패 1. 주체 생략 문장에서 `문의 주세요`를 PHONE으로 만들고 PRODUCT→PHONE 관계를 생성했다.
- 실패 응답을 자동 수정하거나 재프롬프트하지 않는다. 원시 응답을 보존하고 정답 분모에도 남긴다.
- GLiREL 첫 준비는 sklearn 누락으로 실패해 실험 전용 환경에 의존성을 보완했다 (`pipeline-attempt1.meta.json`).
- GLiNER repo의 bin/safetensors 중복 다운로드를 발견해 해당 다운로드 프로세스만 중단하고 safetensors만 받도록 수정했다.
  중단 전 meta는 `pipeline-attempt2.meta.json`에 보존했다. 이 attempt는 추론 전 중단이며 완료 결과가 아니다.
  재시도는 `HF_HUB_DISABLE_XET=1`로 일반 HTTP 다운로드를 사용한다.
- 원래 두 조건이 실행한 소스는 `results/runner-v1.py`에 보존한다. pipeline 최종 소스는 실행 후 별도로 보관한다.

## GLiREL 로더 호환성

- GLiNER 약 1.16GB, GLiREL 약 1.87GB 체크포인트 다운로드 완료.
- 기존 GLiREL 로더는 huggingface_hub 2.x에서 제거된 proxies/resume_download 자동 전달을 요구해 실패했다.
  실패 meta는 `pipeline-attempt3.meta.json`, 해당 소스는 `runner-pipeline-attempt3.py`다.
- 최종 로더는 원래 GLiREL 클래스/설정으로 모델을 생성하되 기본 인코더의 중복 가중치 다운로드를 생략한다.
  생성 중에만 AutoModel.from_pretrained를 config 기반 생성으로 대체하고 전체 GLiREL state를 strict=True로 로드한다.
  missing/unexpected key가 있으면 추론 전에 실패한다. 설치 라이브러리나 추론 forward는 수정하지 않는다.
- GLiREL 전체 state 420개 항목의 strict load 성공. 첫 추론은 라이브러리의 자동 CUDA 인덱스와 CPU 가중치가 충돌했다.
  오류 실행은 `pipeline-attempt4.partial.jsonl`에 보존한다. 이 실행은 최종 비교 표에 포함하지 않는다.
- 재실행은 config.device=cpu와 CUDA_VISIBLE_DEVICES=''를 함께 사용한다. 이 환경변수는 실험 프로세스에만 적용한다.

## 한국어 본 실행 완료

- 세 조건 모두 20개 입력의 원시 응답 기록 완료. 최종 pipeline/joint의 runtime·계약 오류는 0, LLM 계약 오류는 1.
- 객체/전체 관계 F1: pipeline 0.267/0.000, joint 0.817/0.465, LLM 0.943/0.872.
- pipeline의 gold Mention 관계 F1도 0.000. 동일 스키마의 영어 긍정문 2개도 관계 출력이 비었다.
- 이 결과를 한국어 문제로 단정하지 않고 공식 README 예제 라벨의 score를 추가 진단한다.
- offline 영어 진단에서 tokenizer regex 경고가 발생했다. 경고의 실질적 영향은 미분리 상태다.
- 재현용 run.py는 측정에 사용한 모델 revision으로 고정하고 endpoint 음수 인덱스 검증을 보강했다.
  실제 본 실행 소스는 각 meta hash와 대응하는 runner-v1.py/runner-pipeline.py에 별도 보존했다.
- 본 실행 3개의 source/data hash, 20개 고유 입력, 유효 출력 계약, 문서 링크와 채점 동작 검증 통과.

## 최종 진단과 인계

- 공식 README 영어 문장/관계 라벨의 threshold 0 출력은 10개, 최대 score 0.002801, characters 최대 0.001086.
  README의 높은 점수를 재현하지 못해 GLiREL의 유효 비교 기준선 판정을 보류했다.
- 관련 영어 토큰 범위는 공식 예제의 두 객체 위치와 같았다. 언어 문제만으로 설명하지 않는다.
- 정확한 라이브러리/토크나이저 조합의 공식 예제 재현이 GLiREL 후속 실험의 선행 조건이다.
  본 한국어 표본으로 임계값을 조정하여 비교 결과를 덮어쓰지 않는다.
- 최종 결과와 해석, 구현 인계 문서, 환경/원시 출력/실패 실행 기록을 모두 이 디렉터리에 보존했다.

## 후속 조사: 대형 LLM 상시 운영 없는 경로

- PURE식 객체 쌍 분류, 한국어 KLUE RE, 문서 수준 ATLOP/DREEAM, mREBEL을 조사했다.
- 문서 간 entity resolution과 cross-document relation reasoning을 구분하고, 운영 레퍼런스로
  OpenSanctions/nomenklatura와 Splink, 연구 레퍼런스로 CodRED를 확인했다.
- mREBEL 카드에 ko가 명시됨을 확인하고 파라미터/언어/revision metadata를 research/에 보존했다.
- 이번 후속 조사는 모델 실행이나 성능 검증을 포함하지 않는다. CPU 지연과 전체 메모리는 미측정이다.
- 이전 smoke만으로 전용 모델 전반을 배제하지 않고, 한국어 지도학습 관계 분류기와 문서 간 객체 연결을
  다음 독립 실험으로 제안한다. 상세 출처/한계/평가 계획은 research/2026-12-10-relation-extraction-methods.md에 있다.
