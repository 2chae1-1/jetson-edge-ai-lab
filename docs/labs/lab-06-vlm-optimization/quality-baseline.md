# Lab 06-I. 품질 평가 기반 이미지 토큰 예산 비교

**상태 · CPU 사전 검증 및 256토큰 상한 GPU Smoke 완료 / 전체 평가 및 사람 채점 미실행**

## 실험 목적과 배경

이미지 토큰 상한을 줄이면 Vision Encoder 및 Text Decoder의 Prefill에 들어가는 이미지 특징 수와 KV Cache 길이가 달라질 수 있다. 세부 객체·글자 등의 인식 품질 역시 달라질 수 있다. [Lab 05-D](../lab-05-vlm-deployment/README.md#lab-05-d-모델-구조-분석)의 모델 구조 분석과 [06-F](README.md#lab-06-f-bf16과-전체-down_proj-int4-성능-비교)의 실측을 바탕으로 품질을 평가하면서 이미지 토큰 예산을 비교한다.

이번에는 256토큰 상한에서 BF16, Text Decoder 전체 `mlp.down_proj` 28개 INT4의 품질·지연·자원 기준선을 준비한다. 기존 06-F는 단일 질문에서 모두 64개 생성 상한에 도달했고 답변 품질은 미평가였다. 이번 단계에서는 짧은 답변을 요청하고 생성 상한을 128개로 설정해 EOS 종료 기회를 늘린다. 다음 단계에서 동일 평가 항목과 생성 조건을 유지하며 이미지 토큰 상한 128·64를 별도 비교할 수 있다.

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
| 이미지 상한 | 첫 단계 256, 최소 픽셀 64 × (Patch × Merge)² |
| 생성 조건 | 상한 128개, `do_sample=False`, `num_beams=1`, EOS 허용, Seed 42, temperature 1.0, top_p 1.0, top_k 50, TunableOp 비활성화 |
| 실행 순서 | 구성별 프로세스 1개, Q01 Warm-up 1회, 이후 선택된 항목별 1회 측정 |
| 수집 | Streamer 기반 시각, PyTorch CUDA Allocator, `/proc` 및 `tegrastats` 200ms 표본 |

[quality_baseline.py](../../../src/vlm/quality_baseline.py)는 기존 [inference.py](../../../src/vlm/inference.py)의 모델 로딩·이미지 입력·EOS 생성, [benchmark.py](../../../src/vlm/benchmark.py)의 요청 지표·자원 수집·집계, [int4_vlm_smoke_test.py](../../../src/vlm/int4_vlm_smoke_test.py)의 대상 검증과 모듈 교체 코드를 호출한다. 공통 함수의 이미지·생성 상한 및 요청 질문을 인자로 전달할 수 있게 확장했다. 기존 호출의 기본값은 이미지 256 및 생성 64로 유지한다. 향후 상한 64에서는 작은 이미지의 확대 시 반올림으로 상한을 초과하는 경우를 줄이도록 최소 픽셀에 32토큰을 적용한다. 각 요청은 실제 이미지 placeholder 개수와 Grid 계산값을 대조하고 상한을 검사한다.

모델 리비전, 의존성 버전, 명령, 생성 조건 및 교체 대상 검증 기록과 요청별 SHA-256·질문·원본 크기·실제 이미지/전체 입력 토큰 수를 저장한다. 요청 시작은 이미 로딩한 RGB 이미지의 전처리 시점이고 종료는 응답 디코딩 완료 시점이다. TTFT는 첫 토큰 ID 관측까지의 시간이며 Decode tokens/s는 `(생성 토큰 수 - 1) / (마지막 토큰 관측 시각 - 첫 토큰 관측 시각)`으로 계산한다. 생성 길이가 1이면 Decode 처리량은 미정이다. EOS를 포함한 생성 토큰 ID·수·종료 사유·응답을 저장하고, CUDA Allocated/Reserved 현재값·요청 전체 peak, 요청 전후 MemAvailable·Swap 및 요청 중 표본 최소 MemAvailable·최대 Swap을 byte 단위로 기록한다. GPU 장치 검사와 GPU 활동 표본·수집 오류도 기록한다. `gpu_activity_observed`는 성공한 요청 구간에 양수 활동 표본이 있는지 표시한다.

### 일반 SSH 실행 절차

Smoke는 프로젝트 루트의 기존 가상환경에서 다음 두 명령으로 Q01·Q09 두 항목을 측정했다.

```bash
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant bf16 --scope smoke --max-image-tokens 256
./.venv-vlm/bin/python -B src/vlm/quality_baseline.py run --variant int4-all-down-proj --scope smoke --max-image-tokens 256
```

`result.json`의 `status`, 실제 모델·입출력 CUDA 장치, 교체 대상 28개, 이미지 SHA-256, 토큰 수·종료 사유·자원 및 수집 오류·GPU 활동을 확인했다. 다음 전체 평가에서는 아래 두 명령을 순서대로 실행한다. 첫 프로세스 종료 후 다음 구성을 실행하며, 각 구성에서 10개 전체 항목을 측정한다.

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

## 트러블슈팅, 미확인 항목 및 잠재적 위험

- SHA-256 불일치나 원본 파일 누락 시 평가표와 기존 로컬 파일을 확인한다. 정답 확정 또는 질문 수정 시 두 구성에 동일 평가표를 사용한다.
- 메모리 부족, CUDA 할당 실패 및 `tegrastats` 오류가 발생하면 원본 실패 결과와 표본·오류 기록을 확인한다. 강제 종료 시 최종 JSON이 남지 않을 수 있다. 생성 상한 128은 이전 64보다 KV Cache가 더 커질 수 있어 공유 RAM 부족·Swap 증가의 위험이 있다.
- 기존 Smoke의 GPU 실행 성공, GPU 활동, 입출력·시간·메모리·응답은 기록으로 확인했다. 전체 10개 항목의 GPU 평가, 확정 정답 및 사람 채점, 반복 측정은 미완료 상태다. 자원 표본 사이의 순간 메모리·GPU 활동, Swap I/O, 클럭·온도·계측 오버헤드는 미확인이다.
- 후속 128·64 이미지 토큰 상한의 모델 실행과 품질·성능 비교는 미실행 상태다.

## 참고 자료

- [Lab 05 모델 배포 및 기준 성능 기록](../lab-05-vlm-deployment/README.md)
- [Lab 06-F BF16/전체 down_proj INT4 비교](README.md#lab-06-f-bf16과-전체-down_proj-int4-성능-비교)
- [프로젝트 기존 COCO 평가 기록](../../yolo_precision_evaluation.md)
