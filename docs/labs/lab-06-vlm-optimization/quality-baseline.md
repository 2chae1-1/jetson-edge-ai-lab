# Lab 06-I. 품질 평가 기반 이미지 토큰 예산 비교

**상태 · GPU 비교 실행·결과 분석 완료 (BF16·INT4 256 및 BF16 128·64토큰 상한) / 사람 정답 확정·채점 및 반복 측정 미수행**

Lab 06 전체 상태는 **진행 중 — 현재 탐색 종료, 후속 실험 보류**다. 딥엑스 준비를 위해 2026-12-21에 기존 결과의 정리까지 마쳤으며, 추가 GPU 실행과 최적화 구현은 보류했다.

## 실험 목적과 배경

이미지 토큰 상한을 줄이면 Vision Encoder 및 Text Decoder의 Prefill에 들어가는 이미지 특징 수와 KV Cache 길이가 달라질 수 있다. 세부 객체·글자 등의 인식 품질 역시 달라질 수 있다. [Lab 05-D](../lab-05-vlm-deployment/README.md#lab-05-d-모델-구조-분석)의 모델 구조 분석과 [06-F](README.md#lab-06-f-bf16과-전체-down_proj-int4-성능-비교)의 실측을 바탕으로 품질을 평가하면서 이미지 토큰 예산을 비교한다.

256토큰 상한에서 BF16, Text Decoder 전체 `mlp.down_proj` 28개 INT4의 품질·지연·자원 기준선을 준비했다. 기존 06-F는 단일 질문에서 모두 64개 생성 상한에 도달했고 답변 품질은 미평가였다. 이번 단계에서는 짧은 답변을 요청하고 생성 상한을 128개로 설정해 EOS 종료 기회를 늘렸다. 이후 동일 평가 항목과 생성 조건으로 BF16 이미지 토큰 상한 128·64를 비교했다.

## 평가셋 및 정답 확인

프로젝트에서 `data/coco/val2017/`의 JPEG 500장과 `.cache/samples/`의 `bus.jpg`, `test.jpg`를 확인했다. YOLO 실행 과정에서 저장한 탐지 시각화 이미지 및 COCO 벤치마크용 이미지 경로도 확인했다. 기존 원본을 사용하며 탐지 시각화 결과는 평가 입력에서 제외했다. COCO 일부 이미지와 VLM 샘플을 육안으로 조사하여 10장의 이미지와 10개 질문을 선정했다. 평가용 이미지 파일은 기존 원본을 사용했다.

[평가표 CSV](quality_cases.csv)에 프로젝트 기준 상대 경로, SHA-256, 질문 및 정답 작성란을 저장했다. 모든 항목의 정답 상태는 `pending`이며 확정 정답은 0개다. 다음은 항목 구성이다.

| 유형 | ID | 평가 내용 |
| --- | --- | --- |
| 장면 설명 | Q01, Q02 | 장소·물건, 장소·활동 |
| 객체 식별 | Q03, Q04 | 중심 동물 종류 |
| 객체 개수 | Q05, Q06 | 지정 동물의 화면 내 개수 |
| 공간 관계 | Q07, Q08 | 관찰자 기준 좌우 관계 |
| 글자 읽기 | Q09, Q10 | 차량 옆면 및 실외 표지판의 라틴 문자 두 단어 |

요청된 다섯 유형의 항목을 확보했다. OCR은 라틴 문자 두 사례로 한정되며 한글, 작은 글자·다국어·복잡한 문서 등은 표본이 부족하다. 개수·공간 관계도 단순 사례에 한정된다. 편의 표본 선정 결과이며 COCO 전체 또는 일반 VLM 성능을 대표하지 않는다. COCO 인스턴스 어노테이션과 과거 모델 응답을 자동으로 정답으로 사용하지 않는다.

### 사람이 정답을 확정하는 절차

1. 모델 답변을 보기 전에 `quality_cases.csv`의 `image_path` 원본을 직접 확인하고 질문에 맞는 답을 `reference`에 작성한다. 장면 설명은 필수 사실과 허용 표현을 기록하고, 부분적으로 보이는 객체의 개수 기준과 글자의 판독 범위는 필요시 `reference_notes`에 기록한다.
2. 독립적으로 확인 가능한 정답을 작성한 경우에만 `reviewer`와 `reference_status=confirmed`를 입력한다. 모호하거나 판독할 수 없는 경우 `pending`으로 유지한다. `reference_notes`에 모호한 이유를 기록할 수 있다.
3. 두 구성의 응답을 동일 정답과 원본 이미지에 대조한다. BF16 응답도 동일한 기준으로 채점한다. 정답 확정 전에 실행해도 되지만, 확정되지 않은 항목의 모든 품질 점수는 비워둔다.
4. 두 실행을 `compare`로 집계하면 `review.csv`가 만들어진다. 항목별 각 구성의 답변, 종료 사유, 정답 상태·정답·검토자, 아래 4가지 채점 열과 `quality_reviewer`, `review_notes`를 제공한다. 정답을 나중에 확정했다면 기존 평가표를 갱신한 뒤 `compare`를 다시 실행하여 새 채점표를 생성한다.

### 품질 판정 기준

4가지 지표를 독립적으로 판정하고 각 판정의 근거를 `review_notes`에 기록한다. 정답 미확정, 판단 불가 또는 미검토인 열은 공란으로 유지한다.

| 열 | 1 | 0 |
| --- | --- | --- |
| `fact_accuracy` 사실 정확성 | 제시한 핵심 사실이 이미지 및 확정 정답과 일치한다. 객체 종류·개수·관계 및 OCR 단어가 정확하다. | 핵심 사실이 틀리거나 요청된 사실을 하나도 제시하지 못했다. |
| `instruction_following` 질문 준수 | 지정된 대상, 언어, 한 문장·한 단어·숫자만 등의 출력 형식을 따른다. | 대상·질문·출력 형식 중 하나 이상을 위반한다. |
| `unsupported_claims` 근거 없는 주장 | 이미지에서 확인하거나 합리적으로 직접 뒷받침할 수 없는 주장(장소·동력 방식·인물 신원 등)이 하나 이상 있다. | 답변에서 확인 가능한 사실만 제시한다. |
| `answer_completeness` 답변 완결성 | 요청된 모든 사실이나 구성 요소를 전달했고 문장이 의미상 마무리되었다. | EOS 종료 응답 중 요청 요소가 빠지거나 의미상 답변이 미완성이다. |

장면 설명은 정답란의 필수 사실 기준으로 판정한다. 관찰 가능한 동의어는 허용한다. OCR 사실 정확성은 줄바꿈·연속 공백과 대소문자 차이를 제외한 글자와 단어 순서가 맞아야 한다. 원문 표기 준수 여부는 질문 준수에서 기록한다. `unsupported_claims`는 1이 오류 존재를 뜻하므로 낮은 비율이 좋다. 생성 상한에 도달하면 EOS가 함께 생성된 경우도 포함해 잘림 가능성이 있는 `limit_reached_unverified`로 표시하며 `answer_completeness`는 공란으로 유지한다. EOS에 먼저 도달한 경우도 사람이 내용의 완결성을 판정한다.

`score`는 원본 평가표와 채점표의 항목·정답 기록이 일치하는지 확인하고, 확정 정답과 채점자가 없는 점수 및 상한 도달 응답의 완결성 점수를 거부한다. 지표별로 두 구성의 점수가 모두 입력된 항목만 분모에 포함한다. 집계에는 항목 수, 확정 정답 수, 지표별 비교 가능·제외 항목 수와 각 구성의 1 비율을 기록한다. 비교 가능 항목이 없으면 비율은 `null`이다.

## 환경과 구현

| 항목 | 준비 조건 |
| --- | --- |
| 환경 | Jetson Orin Nano Super 8GB, 기존 `.venv-vlm` 및 [의존성](../../../requirements/vlm-jetson.txt) |
| 모델 | Qwen/Qwen3-VL-2B-Instruct, `89644892e4d85e24eaac8bacfd4f463576704203` |
| 구성 | BF16 원본 / 전체 28개 `down_proj` 그룹 크기 128, inner K tiles 2 INT4, BF16 활성값 |
| 추론 | `cuda:0`, BF16, Vision/Text SDPA, 배치 1, KV Cache, 로컬 전용, offload 없음 |
| 이미지 상한 | BF16 256·128·64, INT4 256, 최소 픽셀 min(64, 상한/2) × (Patch × Merge)² |
| 생성 조건 | 상한 128개, `do_sample=False`, `num_beams=1`, EOS 허용, Seed 42, temperature 1.0, top_p 1.0, top_k 50, TunableOp 비활성화 |
| 실행 순서 | 구성별 프로세스 1개, Q01 Warm-up 1회, 이후 선택된 항목별 1회 측정 |
| 수집 | Streamer 기반 시각, PyTorch CUDA Allocator, `/proc` 및 `tegrastats` 200ms 표본 |

[quality_baseline.py](../../../src/vlm/quality_baseline.py)는 기존 [inference.py](../../../src/vlm/inference.py)의 모델 로딩·이미지 입력·EOS 생성, [benchmark.py](../../../src/vlm/benchmark.py)의 요청 지표·자원 수집·집계, [int4_vlm_smoke_test.py](../../../src/vlm/int4_vlm_smoke_test.py)의 대상 검증과 모듈 교체 코드를 호출한다. 공통 함수의 이미지·생성 상한 및 요청 질문을 인자로 전달할 수 있게 확장했다. 기존 호출의 기본값은 이미지 256 및 생성 64로 유지한다. 상한 64에서는 작은 이미지의 확대 시 반올림으로 상한을 초과하는 경우를 줄이도록 최소 픽셀에 32토큰을 적용했다. 각 요청은 실제 이미지 placeholder 개수와 Grid 계산값을 대조하고 상한을 검사한다.

모델 리비전, 의존성 버전, 명령, 생성 조건 및 교체 대상 검증 기록과 요청별 SHA-256·질문·원본 크기·실제 이미지/전체 입력 토큰 수를 저장한다. 요청 시작은 이미 로딩한 RGB 이미지의 전처리 시점이고 종료는 응답 디코딩 완료 시점이다. TTFT는 첫 토큰 ID 관측까지의 시간이며 Decode tokens/s는 `(생성 토큰 수 - 1) / (마지막 토큰 관측 시각 - 첫 토큰 관측 시각)`으로 계산한다. 생성 길이가 1이면 Decode 처리량은 미정이다. EOS를 포함한 생성 토큰 ID·수·종료 사유·응답을 저장하고, CUDA Allocated/Reserved 현재값·요청 전체 peak, 요청 전후 MemAvailable·Swap 및 요청 중 표본 최소 MemAvailable·최대 Swap을 byte 단위로 기록한다. GPU 장치 검사와 GPU 활동 표본·수집 오류도 기록한다. `gpu_activity_observed`는 성공한 요청 구간에 양수 활동 표본이 있는지 표시한다.

### 일반 SSH 실행 절차

Smoke는 프로젝트 루트의 기존 가상환경에서 다음 두 명령으로 Q01·Q09 두 항목을 측정했다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant bf16 --scope smoke --max-image-tokens 256
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant int4-all-down-proj --scope smoke --max-image-tokens 256
```

`result.json`의 `status`, 실제 모델·입출력 CUDA 장치, 교체 대상 28개, 이미지 SHA-256, 토큰 수·종료 사유·자원 및 수집 오류·GPU 활동을 확인했다. 이후 전체 평가에서는 아래 두 명령을 순서대로 실행했다. 첫 프로세스 종료 후 다음 구성을 실행했으며 각 구성에서 10개 전체 항목을 측정했다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant bf16 --scope full --max-image-tokens 256
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant int4-all-down-proj --scope full --max-image-tokens 256
```

### 결과 집계와 분석

모든 신규 실행은 `results/vlm/quality_baseline/` 아래 고유 실행 디렉터리를 생성한다. 이전 Lab 결과 및 재실행 결과를 덮어쓰지 않는다. 실행마다 `result.json`, `resource_samples.csv`, `tegrastats.log`를 기록한다. 오류 시 Python 정상 예외 처리 경로에서 실패 단계와 부분 요청 결과를 기록한다. 두 실행에서 출력된 실제 `result.json` 경로를 다음 명령에 전달한다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py compare --bf16 <BF16-result.json> --int4 <INT4-result.json>
```

동일 범위·리비전·생성 조건·이미지 경로/해시·질문·실제 이미지 및 전체 입력 토큰 수와 INT4 교체 범위를 확인한다. 실패하거나 누락된 항목이 있으면 비교를 중단한다. `comparison.json`에는 Warm-up 제외 구성별 요청 시간, TTFT, Decode 처리량 등의 평균·최소·최대·유효값 수 및 항목별 지표, CUDA 메모리, 시스템 자원, 생성 길이와 종료 사유를 기록한다. 생성 길이가 동일한 항목 수도 명시한다. `review.csv`에 정답 확정 여부에 따라 사람 채점을 입력한 다음 실행한다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py score --review <comparison-directory>/review.csv
```

생성 길이가 다른 경우 요청 시간 차이는 생성한 토큰 수의 영향을 받는다. TTFT, Decode 처리량, 실제 길이 및 종료 조건을 함께 검토하며 요청 시간 감소만으로 연산 가속을 확정할 수 없다. 이 실험에서 항목별 측정은 1회이고 질문·이미지의 구성이 다양하므로 실행 간 변동과 통계적 유의성은 후속 반복으로 검증해야 한다. 품질·시간·메모리를 함께 비교하여 후속 이미지 토큰 예산 비교 기준으로 활용한다.

## 실제 CPU 사전 검증 결과 (2026-12-21 UTC)

사용한 Python은 프로젝트의 `.venv-vlm/bin/python`이다. 모델 가중치 로딩, CUDA 추론 및 추가 패키지 설치 없이 아래 검사에 성공했다.

| 항목 | 검증 결과 |
| --- | --- |
| 평가표 | `quality_baseline.py validate` PASS, 10개 SHA-256 일치 및 RGB 디코딩 성공, 정답 확정 0개 |
| Python 구문 및 CLI | `ast.parse`로 `src/vlm/*.py` 전체 PASS, 신규 `validate/run/compare/score` 도움말·기존 `benchmark.py` 및 `inference_cli.py` 도움말 정상 |
| 생성 및 종료 | CPU 가상 객체로 Greedy 인자 및 EOS 전달, EOS·상한·EOS와 상한 동시 도달·미확인 분기와 토큰 ID 기록 확인, 기존 기본 상한 256/64 확인 |
| 집계 및 채점 | CPU 가상 결과로 Warm-up 제외, 생성 1토큰의 Decode 값 제외, 길이 차이 표시, 조건·누락·SHA-256 불일치 거부, 미확정 정답 채점과 상한 도달 완결성 채점 거부 및 채점표의 항목 쌍 누락 거부 확인. 프로젝트 내부 임시 디렉터리에서 비교 JSON·채점 CSV·품질 요약 JSON의 생성, 두 번 비교 실행의 고유 경로, 미채점 비율 `null` 확인 |
| 실제 Processor | 로컬 AutoProcessor의 CPU 이미지·텍스트 처리로 10개 항목 × 3개 상한에서 placeholder 수와 Grid 계산값 일치, 모든 Tensor CPU 배치 및 상한 검사 통과 |

실제 CPU Processor에서 확인한 이미지 토큰 수는 다음과 같다.

| 상한 | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 247 | 220 | 240 | 160 | 247 | 256 | 160 | 247 | 234 | 234 |
| 128 | 117 | 120 | 110 | 117 | 117 | 121 | 117 | 117 | 117 | 117 |
| 64 | 54 | 60 | 56 | 54 | 54 | 64 | 54 | 54 | 54 | 54 |

CPU 검증 재현 명령은 다음과 같다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py validate
./.venv-vlm/bin/python -B - <<'PY'
import sys
sys.path.insert(0, 'src/vlm')
from common import MODEL_DIR, configure_environment
from quality_baseline import CASE_FILE, load_cases, read_case_image
configure_environment(offline=True)
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
scale = (processor.image_processor.patch_size * processor.image_processor.merge_size) ** 2
for cap in (256, 128, 64):
    counts = []
    for case in load_cases(CASE_FILE):
        image = read_case_image(case, {})
        messages = [{'role': 'user', 'content': [{'type': 'image'},
                                                {'type': 'text', 'text': case['question']}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors='pt',
                           images_kwargs={'min_pixels': min(64, cap // 2) * scale,
                                          'max_pixels': cap * scale})
        count = int((inputs['input_ids'] == processor.image_token_id).sum().item())
        assert 0 < count <= cap
        assert count == int(inputs['image_grid_thw'][0].prod().item()) // processor.image_processor.merge_size**2
        assert all(tensor.device.type == 'cpu' for tensor in inputs.values())
        counts.append(count)
    print(cap, counts)
PY
```

## 실제 GPU Smoke 비교 결과 (2026-12-21 UTC)

기존 두 `result.json`과 [평가표](quality_cases.csv), Q01·Q09의 원본 이미지를 대조했다. 이번 검토 과정에서 GPU를 재실행하지 않았다.

- BF16 결과 · `results/vlm/quality_baseline/smoke-bf16-256-hrc2dmuq/result.json` (05:34:22~05:35:58 UTC)
- INT4 결과 · `results/vlm/quality_baseline/smoke-int4-all-down-proj-256-q2ors3gx/result.json` (05:47:33~05:49:07 UTC)

두 실행 모두 PASS(측정 2/2)이며 모델 리비전, 의존성 버전(PyTorch 2.8.0, Transformers 4.57.6, CUDA 빌드 12.6), 입력 이미지 경로·SHA-256·질문, 실제 입력 토큰·Grid·EOS ID 및 공통 생성 조건이 일치했다. 현재 평가표 해시 및 두 원본 이미지 해시도 기록과 일치했다. 이미지 상한 256, 생성 상한 128, Greedy, Seed 42, 배치 1, KV Cache, SDPA 조건에서 Q01 Warm-up 1회 후 각 항목을 1회 측정했다. INT4는 전체 28개 `down_proj` 교체가 PASS였고, BF16의 교체 개수는 0이다. 양쪽 기록의 모델 파라미터·버퍼, 입력 Tensor·출력은 모두 `cuda:0`이며 GPU 활동이 관측되었다. 자원 수집 오류는 두 실행 모두 비어 있다.

### 시간과 생성 길이

아래 수치는 Warm-up을 제외한 측정값이며 생성 길이는 EOS를 포함한다. 각 셀의 순서는 BF16 / INT4이다.

| 항목 | 이미지 / 전체 입력 토큰 (공통) | 요청 시간 (s) | TTFT (s) | Decode (tokens/s) | 생성 토큰 |
| --- | --- | --- | --- | --- | --- |
| Q01 | 247 / 285 | 10.239 / 10.078 | 0.532 / 0.616 | 9.376 / 9.196 | 92 / 88 |
| Q09 | 234 / 274 | 1.023 / 1.252 | 0.490 / 0.705 | 9.421 / 9.159 | 6 / 6 |
| 평균 | — | 5.631 / 5.665 | 0.511 / 0.660 | 9.398 / 9.178 | 49 / 47 |

두 구성의 모든 측정 응답은 EOS로 종료되었으며 생성 상한에 도달한 항목은 없다. INT4 평균 요청 시간은 0.6% 증가했고 TTFT는 29.2% 증가, Decode 처리량은 2.3% 감소했다. Q01은 생성 길이가 4토큰 짧고 요청 시간이 1.6% 감소했으나 TTFT가 증가했고 Decode 처리량은 감소했다. 생성 길이가 같은 Q09는 요청 시간이 22.4% 증가했다. 2개 항목의 단일 측정으로 가속 여부나 통계적 유의성을 확정하기 어렵다.

### CUDA 메모리

PyTorch CUDA Allocator 기록을 MiB(2²⁰ byte)로 환산했다. 각 셀의 순서는 BF16 / INT4이다.

| 항목 | 요청 종료 Allocated | 요청 Peak Allocated | 요청 종료 / Peak Reserved (각각 동일) |
| --- | --- | --- | --- |
| Q01 | 4068.6 / 3575.1 | 4123.8 / 3630.9 | 4194 / 4356 |
| Q09 | 4068.6 / 3575.1 | 4122.1 / 3629.4 | 4194 / 4356 |

INT4 교체 직후 Allocated 감소량과 두 요청 종료 시 Allocated 차이는 각각 493.5 MiB이다. 요청 Peak Allocated도 약 493 MiB 감소했으나 Reserved는 162 MiB 증가했다. Allocator 수치는 공유 시스템 RAM 전체 사용량과 구분하여 해석한다.

### 원본 이미지 및 응답 사실성 검토

- **Q01** (`data/coco/val2017/000000000139.jpg`) · “사진 속 장소와 눈에 띄는 물건 두 가지를 한국어 한 문장으로 설명하세요.” 원본에는 노란색 계열 벽, 목재 바닥, 왼쪽 TV, 식탁과 의자, 오른쪽 앞 원형 탁자 위 꽃병이 보인다.
  - BF16 · “사진 속 장소는 화이트 컬러의 벽과 목재 바닥이 있는 실내 공간으로, 주방과 거실이 연결되어 있습니다. 눈에 띄는 물건은 화이트 컬러의 벽에 설치된 TV와, 주방에 있는 빨간색 꽃이 담긴 투명한 유리병입니다.” 실내 공간·목재 바닥·TV는 이미지와 부합한다. 벽 색상, TV 설치 형태, 꽃병의 위치·투명 유리 재질은 원본과 차이가 있거나 확인하기 어렵다. 두 문장으로 답했다.
  - INT4 · “사진 속 장소는 화이트 벽과 노란 벽을 가진 실내 공간으로, 식사 공간과 거실 공간이 함께 있는 모습을 보입니다. 눈에 띄는 물건은 화이트 벽과 노란 벽을 가진 실내 공간에서, 식사 공간과 거실 공간이 함께 있는 모습을 보입니다.” 노란 벽과 식사·거실 공간 설명은 원본과 부합한다. 두 번째 문장에서 공간 설명을 반복해 요청한 물건 두 가지를 제시하지 않았으며 두 문장으로 답했다.
- **Q09** (`.cache/samples/bus.jpg`) · “파란 차량 옆면 아래쪽에 흰색으로 크게 적힌 두 단어를 원문 그대로 적으세요.” 원본의 해당 문구는 `cero emisiones`로 읽힌다. BF16은 `cero emisiones`를 출력해 관찰된 문구와 일치하고, INT4는 `MISASUBILLA`를 출력해 문구 및 두 단어 형식과 일치하지 않는다.

위 내용은 원본과 응답을 대조한 관찰 기록이다. 평가표 10개 항목의 정답 상태는 모두 `pending`이며 확정 정답 0개, 채점 기록 0개다. EOS 종료는 응답의 사실성이나 질문 준수를 보장하지 않는다.

## 실제 GPU 전체 평가 비교 결과 (2026-12-21 UTC)

### 실행 조건 및 검증

위 전체 평가 명령의 기존 실행 결과를 읽어 비교했다. 이번 분석은 CPU에서 저장된 JSON과 원본 이미지, 평가표를 검토하는 방식으로 수행했다.

- [BF16 원본 result.json](../../../results/vlm/quality_baseline/full-bf16-256-olgn28fg/result.json) · 06:00:53~06:02:34 UTC, SHA-256 `c58af2e005bd8daa6da397a8cb61c094446304a9d7e3e7ae7b0151afcf2e045e`
- [INT4 원본 result.json](../../../results/vlm/quality_baseline/full-int4-all-down-proj-256-5gzaygem/result.json) · 06:02:57~06:04:42 UTC, SHA-256 `71a2f9e9090be01444714eabcb945d2539542221e6270d5a542d78d2272a0c26`

| 검증 항목 | 확인 결과 |
| --- | --- |
| 실행 및 평가 범위 | 양쪽 `scope=full`, `status=PASS`, `stage=완료`. Q01 Warm-up 1회 및 Q01~Q10 측정 각 1회, 순서 일치, 유효 측정 10/10씩 |
| 모델·환경 | 모델 ID·리비전·경로 일치. Orin, native BF16, CUDA 빌드 12.6, PyTorch 2.8.0, torchvision 0.23.0, Transformers 4.57.6, accelerate 1.11.0, huggingface-hub 0.36.0, safetensors 0.7.0, tokenizers 0.22.2, Pillow 11.3.0 일치 |
| 추론·생성 조건 | 위 환경 표의 BF16 활성값, SDPA(Vision/Text), 배치 1, 이미지 상한 256(최소 65536·최대 262144 pixel), 생성 상한 128, Greedy, KV Cache, Seed 42, temperature 1.0, top_p 1.0, top_k 50, TunableOp 비활성화, 로컬 전용, offload 없음 일치 |
| 평가 입력 | 두 결과의 평가표 SHA-256과 현 파일 해시 일치, 10개 원본 SHA-256 일치. 질문·경로·원본 크기·입력 Tensor 형상과 dtype·Grid·실제 이미지 및 전체 입력 토큰·EOS ID(151645, 151643) 일치 |
| INT4 교체 | BF16 0개, INT4 검증 및 교체 PASS. Text Decoder 0~27층의 `mlp.down_proj` 28개 모두 설치 PASS, 그룹 크기 128, inner K tiles 2. 원본 모듈·가중치 해제, 다른 파라미터 보존, 버퍼 검증 및 packed weight·scale/zero CUDA 배치 기록 확인 |
| CUDA 실행 | 양쪽 모델 파라미터·버퍼 및 device map, 모든 요청 입력 Tensor와 출력 장치가 `cuda:0`. `gpu_activity_observed=true`, Warm-up 포함 모든 요청에서 양수 GPU 활동 표본 관측 |
| 종료 사유 | 측정 10/10씩 `finish_reason=eos`, 생성 ID의 마지막이 EOS이며 관측 토큰 수·저장 ID 개수 일치. 생성 상한 도달 0개, 미확인 종료 0개(두 Warm-up도 EOS) |
| 자원 수집 | 양쪽 `resource_collection.errors={}`, 로딩 및 INT4 교체 단계의 `memory_errors=[]`. 전체 메모리 표본 477 / 502개, GPU 표본 489 / 509개. 모든 요청의 GPU 미파싱 표본 0개 |

기존 `compare_results` 및 `load_cases`를 메모리에서 호출하여 10개 입력 쌍과 교체 범위, 정답 상태를 검증했다. 추가로 공통 조건 전체, Warm-up 수, CUDA 장치, EOS 및 자원 수집 기록을 직접 확인하고, 요청별 타임스탬프로 요청 시간·TTFT·Decode 처리량을 재계산했다. Warm-up 제외 모든 지표의 유효값 수·평균·최소·최대가 원본 `summary`와 일치했다. 비교 함수의 검토 행 20개는 정답 및 채점란이 비어 있음을 확인했다. 저장된 결과와 평가표는 그대로 보존했다.

동일한 기존 비교 함수를 GPU 실행 없이 다시 확인하는 명령은 다음과 같다.

```bash
python3 -B - <<'PY'
import json
import sys
from pathlib import Path
sys.path.insert(0, 'src/vlm')
from quality_baseline import CASE_FILE, load_cases, compare_results
root = Path('results/vlm/quality_baseline')
bf16 = json.loads((root / 'full-bf16-256-olgn28fg/result.json').read_text())
int4 = json.loads((root / 'full-int4-all-down-proj-256-5gzaygem/result.json').read_text())
summary, reviews = compare_results(bf16, int4, load_cases(CASE_FILE))
print(summary['paired_items'], summary['same_generated_length_items'], len(reviews))
PY
```

확인한 출력은 10개 쌍, 생성 길이 동일 7개 쌍, 검토 행 20개다.

### 요청 시간·TTFT·Decode 처리량 및 생성 길이

Warm-up을 제외한 값이며 각 비교 셀은 BF16 / INT4 순서다. 요청 시간과 TTFT는 초, Decode는 tokens/s이며 생성 길이는 EOS를 포함한다. 평균은 항목별 산술 평균이다.

| 항목 | 이미지 / 전체 입력 토큰 (공통) | 요청 시간 (s) | TTFT (s) | Decode (tokens/s) | 생성 토큰 |
| --- | --- | --- | --- | --- | --- |
| Q01 | 247 / 285 | 10.036 / 9.911 | 0.400 / 0.756 | 9.446 / 9.504 | 92 / 88 |
| Q02 | 220 / 251 | 2.913 / 3.251 | 0.347 / 0.526 | 9.360 / 9.548 | 25 / 27 |
| Q03 | 240 / 269 | 0.499 / 0.754 | 0.395 / 0.646 | 9.727 / 9.354 | 2 / 2 |
| Q04 | 160 / 189 | 0.477 / 0.596 | 0.269 / 0.383 | 9.681 / 9.446 | 3 / 3 |
| Q05 | 247 / 280 | 0.454 / 0.644 | 0.350 / 0.534 | 9.760 / 9.252 | 2 / 2 |
| Q06 | 256 / 288 | 0.474 / 0.660 | 0.364 / 0.543 | 9.157 / 8.665 | 2 / 2 |
| Q07 | 160 / 206 | 0.470 / 0.615 | 0.263 / 0.399 | 9.725 / 9.304 | 3 / 3 |
| Q08 | 247 / 301 | 0.562 / 0.762 | 0.355 / 0.545 | 9.732 / 9.278 | 3 / 3 |
| Q09 | 234 / 274 | 0.885 / 1.054 | 0.365 / 0.538 | 9.656 / 9.717 | 6 / 6 |
| Q10 | 234 / 273 | 0.678 / 0.974 | 0.365 / 0.536 | 9.640 / 9.157 | 4 / 5 |
| 평균 | — | 1.745 / 1.922 | 0.347 / 0.541 | 9.588 / 9.322 | 14.2 / 14.1 |

- 전체 10개 요청 시간 합계는 17.448 / 19.223초, 생성 토큰 합계는 142 / 141개다. INT4 평균 요청 시간은 10.2% 증가하고 TTFT는 55.6% 증가했으며 Decode 처리량은 2.8% 감소했다. TTFT는 모든 항목에서 증가했다.
- Q01은 INT4가 4토큰 짧게 생성해 Decode 시간이 줄었고 요청 시간도 1.2% 감소했다. 해당 항목의 Decode 처리량 차이는 +0.6%이며 TTFT는 증가했다. Q02는 INT4가 2토큰 더 생성하고 TTFT가 증가해 Decode 처리량이 2.0% 증가했음에도 요청 시간이 11.6% 길어졌다. Q10은 INT4에서 요청한 두 단어를 모두 생성해 1토큰 더 길었고 TTFT 증가 및 Decode 처리량 감소도 함께 관측됐다.
- 생성 길이가 동일한 Q03~Q09 7개 쌍의 평균 요청 시간은 0.546 / 0.727초(+33.1%), TTFT는 0.337 / 0.513초(+52.0%), Decode 처리량은 9.634 / 9.288 tokens/s(-3.6%)였다. 7개 모두 요청 시간이 증가했다. 이 중 Q03·Q05·Q06·Q07·Q08은 생성 ID까지 일치했다.
- TTFT에는 이미지 전처리, 전송, Vision Encoder 및 첫 토큰 생성 비용이 함께 포함된다. Decode 처리량도 전체 모델의 관측값이며 단일 INT4 연산의 커널 시간을 측정한 값은 아니다. 짧은 응답은 첫 토큰 이후 1~5토큰으로 Decode 처리량을 계산하므로 변동에 민감하다. 현재 기록에서 INT4의 전체 요청 가속은 확인되지 않았다.

### 메모리 및 시스템 자원

Warm-up 제외 모든 요청의 종료 Allocated는 4068.6 / 3575.1 MiB, 종료 및 Peak Reserved는 4194 / 4366 MiB로 각각 일정했다. 다음 표에는 항목별 요청 Peak Allocated와 요청 구간 시스템 표본의 최소 MemAvailable, 최대 Swap used를 비교했다. MiB는 2²⁰ byte이며 순서는 BF16 / INT4이다.

| 항목 | CUDA Peak Allocated (MiB) | 최소 MemAvailable (MiB) | 최대 Swap used (MiB) |
| --- | --- | --- | --- |
| Q01 | 4123.8 / 3630.8 | 683.2 / 445.4 | 1179.8 / 1378.2 |
| Q02 | 4114.9 / 3623.3 | 690.8 / 441.9 | 1179.2 / 1376.5 |
| Q03 | 4121.6 / 3628.8 | 687.2 / 455.1 | 1178.0 / 1394.0 |
| Q04 | 4103.3 / 3609.8 | 686.0 / 476.2 | 1178.0 / 1394.0 |
| Q05 | 4123.0 / 3630.2 | 686.1 / 474.5 | 1177.8 / 1395.5 |
| Q06 | 4125.4 / 3631.2 | 685.4 / 478.9 | 1177.8 / 1422.0 |
| Q07 | 4106.1 / 3612.6 | 685.4 / 479.9 | 1179.0 / 1422.0 |
| Q08 | 4125.6 / 3632.6 | 686.5 / 479.4 | 1179.0 / 1422.0 |
| Q09 | 4122.1 / 3629.3 | 675.2 / 477.2 | 1178.8 / 1422.0 |
| Q10 | 4122.0 / 3629.2 | 675.3 / 476.7 | 1178.8 / 1421.8 |

- INT4 교체 직전/직후 Allocated는 4059.46 → 3565.96 MiB로 493.5 MiB 감소했다. 실제 감소량은 교체 가중치의 예상 저장량 감소와 일치했다. 교체 단계 Peak Allocated는 4224.08 MiB였다.
- 측정 요청 종료 Allocated는 INT4에서 493.5 MiB 감소했고 전체 측정 중 최대 Peak Allocated는 4125.6 / 3632.6 MiB로 약 493.0 MiB 감소했다. 평균 Peak Allocated는 4118.8 / 3625.8 MiB였다. Reserved는 INT4에서 172 MiB 증가했다.
- 요청 중 관측한 전체 최저 MemAvailable은 675.2 / 441.9 MiB, 최고 Swap used는 1179.8 / 1422.0 MiB였다. 첫 측정 요청 직전부터 MemAvailable은 708.8 / 473.2 MiB, Swap used는 1177.0 / 1378.3 MiB로 달랐다. 두 별도 프로세스의 초기 시스템 자원 상태가 달랐고 Jetson은 CPU·GPU가 RAM을 공유하므로 CUDA Allocated 절감량만으로 전체 RAM 여유가 증가했다고 판단하기 어렵다. Swap I/O 및 지연 차이와의 인과관계는 미확인이다.
- 수집 주기는 200ms 설정이다. 측정 요청별 유효 GPU 표본은 BF16 2~49개, INT4 3~48개였다. 짧은 요청은 표본 수가 적고 전체 실행의 표본 간격에도 편차가 있어 순간 최대 사용량과 GPU 활동은 누락될 수 있다.

### 원본 이미지·질문·응답 대조 및 정답 후보

[기존 평가표](quality_cases.csv)의 10개 원본 이미지를 직접 확인했다. 아래 정답 후보는 사람이 원본을 독립적으로 검토할 때 참고할 관찰 내용이다. Q01의 두 응답 전문은 위 Smoke 검토에 기록된 문장과 일치하며, 표에는 주요 구절을 인용했다. Q02~Q10은 저장된 전체 응답을 표시한다.

| 항목과 질문 조건 | 사람이 검토할 정답 후보 및 이미지 근거 | BF16 응답 및 관찰 | INT4 응답 및 관찰 |
| --- | --- | --- | --- |
| Q01 장소와 물건 두 가지, 한국어 한 문장 | 주거 실내의 거실 겸 식사 공간에 TV와 식탁이 보인다. 왼쪽 TV, 가운데 식탁·의자, 앞쪽 꽃병 등 관찰 가능한 물건 중 두 가지 허용 가능 | “화이트 컬러의 벽과 목재 바닥 … 주방과 거실 … 벽에 설치된 TV … 주방에 있는 빨간색 꽃이 담긴 투명한 유리병” — 실내·목재 바닥·TV는 부합. 주된 벽은 노란색 계열이며 TV는 낮은 가구 위에 보인다. 꽃병 위치와 투명 유리 재질은 근거가 불충분하다. 두 문장으로 답함 | “화이트 벽과 노란 벽 … 식사 공간과 거실 공간”을 두 문장에서 반복. 실내와 식사·거실 공간은 부합하지만 요청한 두 물건을 누락했고 한 문장 조건 위반 |
| Q02 장소와 사람들의 활동, 한국어 한 문장 | 해변에서 사람들이 말을 타고 있다. 바다와 모래사장, 말에 탄 인물들이 보임 | “사진 속 장소는 해변이며, 사람들이 말을 타고 있는 활동을 하고 있습니다.” — 장소·활동 및 한 문장 조건과 부합 | “사진 속 장소는 해변이며, 사람들이 말라를 농사하는 활동을 하고 있습니다.” — 해변은 부합하나 농사한다는 활동은 이미지 근거가 없고 “말라를” 표현도 부자연스러워 승마를 정확히 전달하지 못함. 한국어 한 문장 형식은 충족 |
| Q03 중앙 동물, 한국어 한 단어 | 곰. 둥근 귀와 곰의 얼굴·털이 화면 중앙에 보임 | `곰` — 이미지 및 형식과 부합 | `곰` — 이미지 및 형식과 부합 |
| Q04 중앙 동물, 한국어 한 단어 | 기린. 중앙의 기린 머리, 긴 목, 갈색 반점이 보임 | `giraffe` — 동물 종류는 부합하나 한국어 조건 위반 | `거북` — 한국어 한 단어 형식은 충족하나 동물 종류 오류 |
| Q05 얼룩말 개수, 숫자만 | `3`. 왼쪽·가운데·오른쪽에 각각 한 마리씩 구분됨 | `3` — 개수 및 형식과 부합 | `3` — 개수 및 형식과 부합 |
| Q06 기린 개수, 숫자만 | `2`. 크기가 다른 두 기린의 머리와 몸통이 구분됨 | `2` — 개수 및 형식과 부합 | `2` — 개수 및 형식과 부합 |
| Q07 관찰자 기준 변기가 세면대의 좌/우 중 어디인지, 한 단어 | 왼쪽. 변기는 사진 왼쪽, 세면대는 오른쪽에 있음 | `왼쪽` — 관계 및 형식과 부합 | `왼쪽` — 관계 및 형식과 부합 |
| Q08 관찰자 기준 벽난로가 키 큰 나무 장식장의 좌/우 중 어디인지, 한 단어 | 왼쪽. 검은 벽난로는 사진 왼쪽, 키 큰 목재 장식장은 오른쪽에 있음 | `왼쪽` — 관계 및 형식과 부합 | `왼쪽` — 관계 및 형식과 부합 |
| Q09 파란 차량 옆면 아래 흰색 두 단어, 원문 그대로 | `cero emisiones`. 파란 버스 옆면 아래쪽 흰색 소문자 두 줄로 보임 | `cero emisiones` — 두 단어 및 원문과 부합 | `MISASUBILLA` — 해당 문구와 불일치하며 두 단어 조건 위반 |
| Q10 신호등 바로 아래 표지판의 가장 큰 아래쪽 두 단어, 원문 그대로 | `TRAFFIC LIGHT`. 표지판 아래쪽에 대문자로 위아래 두 줄 인쇄됨 | `TRAFFIC` — 첫 단어는 부합하지만 `LIGHT` 누락 및 두 단어 조건 위반 | `TRAFFIC LIGHT` — 두 단어 및 원문과 부합 |

반복은 Q01 INT4에서 공간 설명을 되풀이한 사례가 확인됐다. Q02~Q10의 양쪽 응답에서 뚜렷한 반복은 관찰되지 않았다. 모든 항목이 EOS로 종료되고 생성 상한에 도달하지 않아 생성 상한 때문에 잘린 사례는 관측되지 않았다. Q01 INT4와 Q10 BF16은 EOS로 종료됐으나 요구 내용이 빠진 응답이다.

두 구성은 Q03·Q05·Q06·Q07·Q08에서 동일 응답을 생성했다. Q04·Q09에서 INT4의 사실 오류가 관찰됐고 Q10에서는 INT4가 BF16에서 누락된 단어까지 출력했다. Q01·Q02 역시 두 구성의 설명 품질에 차이가 있다. 이러한 기록은 원본과 각 응답을 대조한 평가 전 관찰이며, 평가표의 10개 정답 상태는 모두 `pending`, 확정 정답 0개, 사람 채점 0개다. 채점 지표별 비율 및 양자화에 따른 품질 변화의 정량화는 독립적인 사람 검토 후 수행한다.

## 실제 BF16 이미지 토큰 예산 비교 결과 (2026-12-21 UTC)

256토큰 상한 INT4에서 CUDA Allocated 감소, TTFT·요청 시간 증가와 응답 변화가 관측되어 이미지 토큰 축소 효과는 BF16으로 비교했다. 이번 정리에는 아래 지정된 원본 세 개를 사용했다.

| 상한 | 원본 결과 (프로젝트 상대 경로) | 실행 시각 (UTC) |
| --- | --- | --- |
| 256 | `results/vlm/quality_baseline/full-bf16-256-olgn28fg/result.json` | 06:00:53~06:02:34 |
| 128 | `results/vlm/quality_baseline/full-bf16-128-qme65b1k/result.json` | 06:11:30~06:13:05 |
| 64 | `results/vlm/quality_baseline/full-bf16-64-u6f88vrp/result.json` | 06:34:13~06:35:37 |

기존 128·64 실행에 기록된 명령은 아래와 같다. 이번 정리는 저장 결과의 CPU 분석만 수행했다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant bf16 --scope full --max-image-tokens 128
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant bf16 --scope full --max-image-tokens 64
```

세 결과는 각각 전체 평가 PASS(10/10), Q01 Warm-up 1회 및 항목별 측정 1회다. 모델 리비전·의존성·GPU·BF16 배치·SDPA·생성 조건·계측 조건, 평가표 및 원본 이미지 SHA-256, 질문과 순서가 일치했다. 모든 요청에서 `cuda:0` 입력·출력, 양수 GPU 활동 표본, EOS 종료, 생성 ID 개수와 Streamer 관측 토큰 수 일치를 확인했다. 생성 상한 도달 및 자원 수집 오류는 없었다. 이미지 토큰 수는 Grid 계산값 및 위 CPU Processor 사전 검증 결과와 일치했다. 이미지 최소 픽셀은 256·128 조건에서 65536, 64 조건에서 32768이며 최대 픽셀은 각각 262144, 131072, 65536이다.

### 실제 이미지 토큰·시간·생성 길이

Warm-up을 제외했으며 각 셀은 256 / 128 / 64 순서다. 생성 토큰 수는 EOS를 포함한다.

| 항목 | 이미지 토큰 | 요청 시간 (s) | TTFT (s) | Decode (tokens/s) | 생성 토큰 |
| --- | --- | --- | --- | --- | --- |
| Q01 | 247 / 117 / 54 | 10.036 / 8.687 / 5.839 | 0.400 / 0.495 / 0.211 | 9.446 / 9.523 / 9.598 | 92 / 79 / 55 |
| Q02 | 220 / 120 / 60 | 2.913 / 2.790 / 2.685 | 0.347 / 0.286 / 0.201 | 9.360 / 9.588 / 9.669 | 25 / 25 / 25 |
| Q03 | 240 / 110 / 56 | 0.499 / 0.373 / 0.307 | 0.395 / 0.269 / 0.202 | 9.727 / 9.731 / 9.680 | 2 / 2 / 2 |
| Q04 | 160 / 117 / 54 | 0.477 / 0.460 / 0.394 | 0.269 / 0.250 / 0.188 | 9.681 / 9.597 / 9.781 | 3 / 3 / 3 |
| Q05 | 247 / 117 / 54 | 0.454 / 0.351 / 0.291 | 0.350 / 0.248 / 0.187 | 9.760 / 9.813 / 9.730 | 2 / 2 / 2 |
| Q06 | 256 / 121 / 64 | 0.474 / 0.346 / 0.298 | 0.364 / 0.243 / 0.193 | 9.157 / 9.818 / 9.646 | 2 / 2 / 2 |
| Q07 | 160 / 117 / 54 | 0.470 / 0.441 / 0.392 | 0.263 / 0.236 / 0.186 | 9.725 / 9.836 / 9.749 | 3 / 3 / 3 |
| Q08 | 247 / 117 / 54 | 0.562 / 0.448 / 0.392 | 0.355 / 0.241 / 0.184 | 9.732 / 9.703 / 9.707 | 3 / 3 / 3 |
| Q09 | 234 / 117 / 54 | 0.885 / 0.756 / 0.720 | 0.365 / 0.240 / 0.195 | 9.656 / 9.723 / 9.544 | 6 / 6 / 6 |
| Q10 | 234 / 117 / 54 | 0.678 / 0.561 / 0.600 | 0.365 / 0.251 / 0.187 | 9.640 / 9.719 / 9.707 | 4 / 4 / 5 |
| 평균 | 224.5 / 117.0 / 55.8 | 1.745 / 1.521 / 1.192 | 0.347 / 0.276 / 0.193 | 9.588 / 9.705 / 9.681 | 14.2 / 12.9 / 10.6 |

- 256 대비 128·64에서 평균 실제 이미지 토큰은 각각 47.9%·75.1% 감소했다. 평균 전체 입력 토큰은 261.6 → 154.1 → 92.9개였다.
- 평균 요청 시간은 각각 12.8%·31.7%, TTFT는 20.6%·44.3% 감소했다. 평균 Decode 처리량은 1.22%·0.97% 증가하는 수준이었다. 평균 Decode 시간은 1.396 → 1.244 → 0.997초이며 생성 토큰 합계는 142 → 129 → 106개다.
- Q01의 생성 길이는 92 → 79 → 55개, Decode 시간은 9.634 → 8.191 → 5.626초로 줄었다. 256에서 64로 줄일 때 전체 10개 요청 시간 합계의 감소량 5.530초 중 Q01 감소량은 4.198초(약 75.9%)다. 길이 변화의 영향을 크게 받았다. 128의 Q01 TTFT는 오히려 증가했으며 전처리 시간도 0.026 → 0.124초로 증가했다. 해당 변동의 원인은 미확인이다.
- 생성 길이가 동일한 256/128의 Q02~Q10 9개 쌍에서는 평균 요청 시간 0.823 → 0.725초, TTFT 0.341 → 0.251초, Decode 9.604 → 9.725 tokens/s였다. 256/64의 Q02~Q09 8개 쌍에서는 각각 0.842 → 0.685초, 0.339 → 0.192초, 9.600 → 9.688 tokens/s였다. 동일 길이에서도 TTFT 감소가 관측됐다. Q10은 64에서 1토큰 더 생성했고 128보다 요청 시간이 늘었다.
- TTFT는 전처리·전송·Vision·Prefill과 첫 토큰 관측까지의 비용을 포함한다. 입력 축소로 첫 토큰까지의 시간이 감소한 경향은 확인했으나 개별 연산의 커널 가속은 미측정이다. Decode 처리량 변화는 작고 짧은 응답에서는 표본 토큰도 적어 연산 가속이나 통계적 유의성을 확정할 수 없다.

### 메모리 및 시스템 자원

측정 10개 요청의 기록을 MiB로 환산했다.

| 지표 | 256 | 128 | 64 |
| --- | ---: | ---: | ---: |
| 요청 종료 CUDA Allocated (모든 항목 동일) | 4068.6 | 4068.6 | 4068.6 |
| 평균 요청 Peak Allocated | 4118.8 | 4097.7 | 4085.7 |
| 최대 요청 Peak Allocated | 4125.6 | 4099.9 | 4087.6 |
| 요청 종료 / Peak Reserved (모든 항목 동일) | 4194 | 4144 | 4134 |
| 요청 중 최소 MemAvailable 표본 | 675.2 | 634.5 | 907.7 |
| 요청 중 최대 Swap used 표본 | 1179.8 | 1276.0 | 1382.8 |
| 첫 측정 직전 MemAvailable | 708.8 | 644.8 | 936.1 |
| 첫 측정 직전 Swap used | 1177.0 | 1269.8 | 1381.3 |

256 대비 64에서 최대 Peak Allocated가 약 38.0 MiB, Reserved가 60 MiB 감소했다. 요청 종료 Allocated는 동일했다. 공유 RAM과 Swap 초기 상태가 구성마다 달라 시스템 메모리 차이 전체를 이미지 토큰 축소 효과로 귀속할 수 없다. GPU 자원 표본 수는 요청별 256에서 2~49개, 128에서 1~42개, 64에서 1~28개여서 순간 최대치 및 Swap I/O는 미확인이다.

### 질문별 응답 변화

위 원본 이미지 관찰 및 정답 후보를 참고해 저장된 응답의 변화를 기록했다. 독립적인 사람 정답 확정과 채점은 미수행이다.

| 항목 | 256 | 128 | 64 | 관찰 |
| --- | --- | --- | --- | --- |
| Q01 | 주방·거실, TV·꽃병(두 문장) | 실내, 냉장고·꽃병 | 주방, TV·꽃병 | 128·64는 한 문장, 냉장고·주방 및 꽃병 재질은 이미지 근거가 불충분하거나 재검토 필요 |
| Q02 | 해변에서 승마 | 동일 | 동일 | 장소·활동 유지 |
| Q03 | 곰 | 곰 | 곰 | 동일 |
| Q04 | giraffe | giraffe | giraffe | 동물 종류 유지, 한국어 조건 위반 지속 |
| Q05 | 3 | 3 | 3 | 얼룩말 개수 유지 |
| Q06 | 2 | 2 | 2 | 기린 개수 유지 |
| Q07 | 왼쪽 | 왼쪽 | 왼쪽 | 변기와 세면대 관계 유지 |
| Q08 | 왼쪽 | 왼쪽 | 왼쪽 | 벽난로와 장식장 관계 유지 |
| Q09 | cero emisiones | cero emisiones | centro emisiones | 64에서 첫 단어 변화, 기존 이미지 관찰과 불일치 |
| Q10 | TRAFFIC | TRAFFIC | TRAFFIC LIGHT | 64에서 누락되던 두 번째 단어 출력 |

256/128은 Q02~Q10의 생성 ID가 모두 일치했고 256/64는 Q02~Q08의 생성 ID가 일치했다. 64에서 OCR 두 사례의 응답 변화 방향이 서로 다르며 장면 설명도 변했다. 정량적인 품질 보존 여부와 적정 이미지 상한은 미확정이다.

### 집계 재현 및 검증

기존 `measured_requests`, `request_metrics`, `summarize_requests`를 재사용했다. 동일 상한의 BF16/INT4 비교 전용 `compare_results`는 위 256 비교에서 사용했으며, 다른 이미지 상한의 BF16 비교는 메모리에서 직접 집계했다. 아래 명령은 모델을 로딩하지 않고 저장된 JSON에서 위 지표를 재계산한다.

```bash
./.venv-vlm/bin/python -B - <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean
sys.path.insert(0, 'src/vlm')
from quality_baseline import CASE_FILE, load_cases, measured_requests
from benchmark import request_metrics, summarize_requests
from common import sha256_file
root = Path('results/vlm/quality_baseline')
cases = load_cases(CASE_FILE)
for name in ('full-bf16-256-olgn28fg', 'full-bf16-128-qme65b1k',
             'full-bf16-64-u6f88vrp'):
    path = root / name / 'result.json'
    result = json.loads(path.read_text())
    assert result['cases'] == cases
    assert result['case_file_sha256'] == sha256_file(CASE_FILE)
    requests = measured_requests(result, 'bf16')
    for request in requests:
        assert request_metrics(request['timestamps_ns'], request['generated_tokens']) == request['metrics']
    summary = summarize_requests(result['requests'])
    assert summary == result['summary']
    print(name, sha256_file(path), summary)
    print('means:', {key: mean(q[key] for q in requests)
                     for key in ('image_tokens', 'prompt_tokens', 'generated_tokens')})
    for key in ('allocated_bytes', 'reserved_bytes', 'max_allocated_bytes', 'max_reserved_bytes'):
        values = [q['cuda_after'][key] / 2**20 for q in requests]
        print(key, mean(values), max(values))
    print('MemAvailable min:', min(q['resources']['mem_available_sample_min_bytes']
                                  for q in requests) / 2**20)
    print('Swap max:', max(q['resources']['swap_used_sample_max_bytes']
                           for q in requests) / 2**20)
    for q in requests:
        print(q['item_id'], q['image_tokens'], q['generated_tokens'], q['metrics'], q['response'])
PY
```

원본 `summary`와 타임스탬프 재계산 및 집계값이 모두 일치했다. 세 지정 원본과 기존 결과·평가표를 보존했다. 별도 64토큰 기록 `full-bf16-64-qqf95qbl`은 PASS, `full-bf16-64-x5jqxqx4`는 사전 확인 단계의 `KeyboardInterrupt`로 FAIL(요청 0개)이었다. 이 두 기록은 지정 비교에서 제외했으며 구성별 통제된 반복 측정과 통계 검증은 미수행 상태다.

## 트러블슈팅, 미확인 항목 및 잠재적 위험

- SHA-256 불일치나 원본 파일 누락 시 평가표와 기존 로컬 파일을 확인한다. 정답 확정 또는 질문 수정 시 두 구성에 동일 평가표를 사용한다.
- 메모리 부족, CUDA 할당 실패 및 `tegrastats` 오류가 발생하면 원본 실패 결과와 표본·오류 기록을 확인한다. 강제 종료 시 최종 JSON이 남지 않을 수 있다. 생성 상한 128은 이전 64보다 KV Cache가 더 커질 수 있어 공유 RAM 부족·Swap 증가의 위험이 있다.
- 기존 Smoke, BF16·INT4 256 및 BF16 128·64의 전체 GPU 비교 실행·결과 분석을 완료했다. 정답 확정 0개, 사람 채점 0개이며 구성별 통제된 반복 측정은 미수행이다. 자원 표본 사이의 순간 메모리·GPU 활동, Swap I/O, 클럭·온도·계측 오버헤드는 미확인이다.
- 128·64 INT4 평가, 양자화와 이미지 축소의 결합 효과, 정량 품질 비교 및 추가 최적화 실험은 보류했다. 현재 탐색은 종료했으며 Lab 06 전체 목표는 진행 중이다.

## 참고 자료

- [Lab 05 모델 배포 및 기준 성능 기록](../lab-05-vlm-deployment/README.md)
- [Lab 06-F BF16/전체 down_proj INT4 비교](README.md#lab-06-f-bf16과-전체-down_proj-int4-성능-비교)
- [프로젝트 기존 COCO 평가 기록](../../yolo_precision_evaluation.md)
