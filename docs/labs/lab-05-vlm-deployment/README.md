# Lab 05. On-Device VLM Deployment

**상태 · Completed (05-A~F 완료)**

Jetson Orin Nano Super 8GB에서 이미지와 자연어 질문을 입력받아 답변을 생성하는 VLM을 로컬에 배포하는 실험이다. 모델 후보는 Vision Encoder와 LLM의 크기, 이미지당 Vision Token 수, 컨텍스트 길이에 따른 메모리 요구량, ARM64·CUDA Runtime 지원 여부를 기준으로 검토한다. Lab 05-B에서 고정 조건의 최초 GPU 추론 및 한국어 응답 생성에 성공했으며, Lab 05-C에서 두 이미지와 세 질문으로 CLI의 실제 GPU 추론 및 결과 저장을 확인했다. Lab 05-D에서는 고정 모델 설정, 설치된 Transformers 소스 및 기존 결과를 대조하여 모델 구조와 토큰 처리 과정을 분석했다. Lab 05-E에서 고정 조건의 GPU 기준 성능과 자원 사용량을 측정했으며, Lab 05-F에서 이미지 처리, Prefill, Decode의 실제 호출과 시간·메모리 비용을 비교했다.

| Sub Lab | 주제 | 실험 계획 | 상태 |
| --- | --- | --- | --- |
| 05-A | Model Selection | 경량 VLM 후보 선정 및 격리 환경 설계 | 완료 |
| 05-B | Initial Deployment | 로컬 가중치 로드, 실제 모델·Tensor 장치 및 첫 응답 확인 | 완료 |
| 05-C | Inference Pipeline | 이미지 전처리, 질문 토큰화, Vision Token 결합, 답변 생성까지 구현 | 완료 |
| 05-D | Model Architecture | Vision Encoder, 연결 모듈, LLM의 입력과 출력 및 메모리 역할 분석 | 완료 |
| 05-E | Performance Benchmark | TTFT(Time to First Token), 생성 Tokens/sec, RAM, GPU 사용률 측정 | 완료 |
| 05-F | Bottleneck Analysis | 이미지 처리, Prefill, Decode 구간의 시간 및 메모리 비교 | 완료 |

## Lab 05-A. 모델 후보 및 환경 설계

- 우선 후보는 `Qwen/Qwen3-VL-2B-Instruct`로 선정했다. 공식 저장소의 16bit Safetensors 가중치는 약 4.26 GB이며, Transformers에서 Qwen3-VL 모델 클래스를 지원한다. Lab 05-A 당시 모델 다운로드 및 추론 검증은 남아 있었으며, Lab 05-B에서 다운로드와 최초 추론 성공을 확인했다. [공식 모델 카드](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [파일 목록](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/main)
- 기존 Lab 04 환경은 Python 3.10.12, aarch64, JetPack 6.2.1, CUDA 12.6 기반이다. PyTorch 2.8.0, Torchvision 0.23.0과 NumPy 1.26.4를 유지하며 시스템 site-packages를 참조하지 않는 별도 `.venv-vlm`을 구성했다.
- [주요 의존성 버전 제약](../../../requirements/vlm-jetson.txt)은 PyTorch, NumPy, Transformers 4.57.6, Accelerate 1.11.0 등 Python 3.10 및 PyTorch 2.8.0의 메타데이터 요구 조건을 충족하는 후보 버전을 고정한다. 전체 전이 의존성의 버전 및 해시를 고정하는 Lockfile은 설치 결과를 기반으로 별도 작성할 수 있다. [Transformers 의존성 명세](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/dependency_versions_table.py) · [Accelerate 의존성 명세](https://github.com/huggingface/accelerate/blob/v1.11.0/setup.py)
- [환경 구성 스크립트](../../../scripts/setup_vlm_env.sh)는 기존 `.cache/virtualenv.pyz`를 이용하고, PyTorch·Torchvision·NumPy의 기존 캐시 휠을 SHA-256 및 내부 메타데이터 검증 후 `.cache/vlm/wheels/`에 복사한다. 일반 의존성은 PyPI의 바이너리 휠을 사용하며 설치용 캐시와 임시 파일은 `.cache/vlm/`에 저장한다. 캐시 파일이 누락되거나 해시가 다르면 중단한다.
- 사용자가 일반 SSH 터미널에서 `.venv-vlm` 설치, `pip check`, 주요 패키지 버전 및 로컬 휠 출처 검증의 PASS를 확인했다. 환경 구성 명령은 프로젝트 루트에서 `./scripts/setup_vlm_env.sh`이며 기존 환경이 있을 경우 스크립트는 중단된다.

### 실제 환경 및 CUDA 검증 결과

사용자가 일반 SSH 터미널에서 확인한 결과를 기록했다.

| 검증 항목 | 실제 결과 |
| --- | --- |
| `.venv-vlm` 설치 및 `pip check` | PASS |
| 패키지 버전 및 로컬 휠 출처 | PASS |
| PyTorch / CUDA 빌드 | 2.8.0 / 12.6 |
| CUDA 사용 가능 / GPU | True / Orin |
| 네이티브 BF16 지원 | True |
| FP16 CUDA 행렬 곱셈 | 256×256 ones 행렬 두 개의 곱셈 결과 256 |
| BF16 CUDA 행렬 곱셈 | 256×256 ones 행렬 두 개의 곱셈 결과 256 |
| CUDA 동기화 및 결과 검증 | PASS |

소규모 CUDA 행렬 곱셈의 정상 실행을 확인한 결과이며, Lab 05-B에서 최초 VLM 추론의 연산 호환성과 CUDA 메모리 할당량을 확인했다.

Lab 05-A의 `free -h` 조회에서 전체 7.4 GiB, 가용 4.3~4.4 GiB의 공유 RAM을 확인했다. 당시 모델 가중치 약 3.97 GiB에 Vision Encoder의 중간 활성값, KV Cache 및 CUDA Runtime용 메모리가 추가로 필요해 16bit 추론의 OOM 가능성을 고려했다. Lab 05-B에서는 제한된 입력·생성 토큰 조건으로 BF16 추론에 성공했다.

## Lab 05-B. 최초 배포 및 기능 검증

### 모델 다운로드

공식 모델 저장소에서 다음 커밋과 파일 크기를 조회하여 고정했다. [공식 Hub 메타데이터](https://huggingface.co/api/models/Qwen/Qwen3-VL-2B-Instruct?blobs=true) · [고정 리비전 파일 목록](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

| 항목 | 고정값 |
| --- | --- |
| 모델 | `Qwen/Qwen3-VL-2B-Instruct` |
| Commit SHA | `89644892e4d85e24eaac8bacfd4f463576704203` |
| 가중치 | `model.safetensors` (BF16, 4,255,140,312 bytes) |
| 가중치 SHA-256 | `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0` |
| 예상 다운로드 용량 | 4,266,640,306 bytes (약 4.27 GB / 3.97 GiB) |

[다운로드 스크립트](../../../src/vlm/download_model.py)는 가중치, 모델 및 생성 설정, Chat Template, 토크나이저 파일, 이미지·비디오 전처리 설정을 포함한 10개 파일만 요청한다. Qwen3-VL의 AutoProcessor는 이미지 입력만 사용하는 경우에도 Video Processor를 구성하므로 `video_preprocessor_config.json`을 포함한다. 파일별 크기와 가중치의 SHA-256은 다운로드 후 검증한다.

Hub 캐시는 `models/vlm/hub/`에 구성한다. 파일 본문은 Hub의 `blobs/`에 저장되고 커밋별 `snapshots/` 경로에서는 Symbolic Link로 참조한다. 최초 추론도 이 스냅샷 경로를 그대로 사용하므로 별도의 모델 복사본을 만들 필요가 없다. Xet 청크 캐시는 비활성화하고 기타 캐시 및 임시 파일은 `.cache/vlm/`에 둔다. 다운로드가 중단되면 Hub의 미완성 파일이 프로젝트 내부에 남을 수 있다. 캐시 메타데이터 및 파일시스템 여유 공간도 고려해야 한다. [Hugging Face Hub 0.36.0 캐시 구조](https://huggingface.co/docs/huggingface_hub/v0.36.0/en/guides/manage-cache)

다운로드 재현 명령은 다음과 같다. 프로젝트 루트에서 실행한다.

```bash
./.venv-vlm/bin/python -B src/vlm/download_model.py --download
```

다운로드된 고정 리비전의 로컬 스냅샷 `models/vlm/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203`에 대상 파일 10개가 존재한다. 최초 추론은 해당 스냅샷을 사용했고, 사전 파일 존재·크기 검사를 통과했다. 다운로드 단계에서 파일 크기·가중치 SHA-256 검증 PASS를 확인했다. 근거는 사용자 제공 터미널 출력이며 추론 `result.json`에는 포함되지 않는다.

### 최초 추론 구현

[기능 검증 스크립트](../../../src/vlm/smoke_test.py)는 다운로드한 고정 리비전의 로컬 스냅샷과 기존 `.cache/samples/bus.jpg` (810×1080)를 사용한다. 실행 전에 필수 모델 파일의 존재 및 크기를 검사하고, 오프라인 설정과 `local_files_only=True`를 적용한다.

| 실행 조건 | 설정 |
| --- | --- |
| 모델 및 장치 | 전체 모델 BF16, `device_map={"": "cuda:0"}` |
| Attention | PyTorch SDPA |
| 배치 | 1 (이미지 1장) |
| 이미지 토큰 | 최대 256개, 전처리 결과 검사 |
| 생성 | 최대 64개 신규 토큰, greedy decoding (`do_sample=False`, `num_beams=1`) |
| KV Cache | 사용 (`use_cache=True`) |
| 로컬 전용 | `local_files_only=True` |
| 질문 | 이 이미지에 어떤 내용이 보이는지 한국어로 간단히 설명해 주세요. |
| CPU/Disk offload | 사용 안 함 |

모델의 Vision Patch 크기(16)와 Spatial Merge 크기(2)를 기반으로 토큰당 픽셀 수를 계산하고 전처리의 최대 픽셀 수를 `256 × (16 × 2)² = 262,144`로 제한한다. 이미지 토큰은 `input_ids`에 포함된 이미지 placeholder 개수로 집계하고 `image_grid_thw` 및 Merge 크기를 이용한 계산값과 대조한다. 생성 전에 256개 초과 여부를 검사한다. [고정 리비전 모델 설정](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json)

```bash
./.venv-vlm/bin/python -B src/vlm/smoke_test.py
```

스크립트는 모델 로딩, 전처리, 생성 단계를 출력하고 모델 파라미터의 실제 장치·dtype, Buffer 장치, Device Map, Attention 구현, CUDA 입력 및 출력 장치를 검사한다. 이미지 토큰 수, 입력·생성 토큰 수(EOS 포함), 응답, 실행 명령, 라이브러리 버전 및 실행 조건을 `results/vlm/smoke_test/run-*/result.json`에 기록한다. CUDA 최대 Allocated/Reserved는 모델 로딩 직전부터 생성 종료까지의 PyTorch CUDA Allocator 기준 byte 단위로 저장하며 Jetson의 시스템 전체 공유 RAM 사용량과는 측정 범위가 다르다. OOM 등 Python 예외 발생 시 실패 단계와 오류를 기록하고 종료한다. 정밀도 변경 및 offload를 이용한 자동 재시도는 수행하지 않는다.

### 최초 GPU 추론 결과

일반 VSCode SSH 터미널에서 실행한 결과이며, 실행 시작 시각은 `2026-12-18T03:41:59.015574+00:00`(UTC)이다. 모델, 리비전 및 실행 조건은 위 표와 일치한다. 실행 디렉터리는 `/home/linux/jetson-edge-ai-lab`이며 재현 명령은 위 최초 추론 명령과 같다. 원본 결과는 [result.json](../../../results/vlm/smoke_test/run-4xbaxi2g/result.json)에 저장되었다.

| 실행 환경 | 실제 결과 |
| --- | --- |
| GPU / CUDA 빌드 / 네이티브 BF16 지원 | Orin / 12.6 / True |
| PyTorch / Torchvision | 2.8.0 / 0.23.0 |
| Transformers / Accelerate | 4.57.6 / 1.11.0 |
| huggingface-hub / Safetensors | 0.36.0 / 0.7.0 |
| Tokenizers / Pillow | 0.22.2 / 11.3.0 |

| 검증 항목 | 실제 결과 |
| --- | --- |
| 전체 파라미터 장치 / dtype | `cuda:0` / `torch.bfloat16` |
| Buffer 장치 / Device Map | `cuda:0` / `{"": "cuda:0"}` |
| Text / Vision Attention | `sdpa` / `sdpa` |
| 입력 Tensor | 모두 `cuda:0`, `pixel_values`는 `torch.bfloat16`, 나머지는 `torch.int64` |
| 출력 Tensor 장치 | `cuda:0` |
| 원본 이미지 크기 (W×H) | 810×1080 |
| 이미지 SHA-256 | `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63` |
| 전처리 픽셀 범위 | 65,536~262,144 |
| `image_grid_thw` | `[[1, 36, 26]]` |
| 이미지 토큰 | 234 / 상한 256 |
| 전체 입력 토큰 | 266 |
| 생성 토큰 | 64 / 상한 64 |
| CUDA 최대 Allocated | 4,320,846,848 bytes |
| CUDA 최대 Reserved | 4,364,173,312 bytes |
| 최종 단계 / 상태 | 생성 / PASS |

이미지 토큰은 `1 × 36 × 26 ÷ 2² = 234`로 전처리 결과와 일치했다. 전체 파라미터·Buffer·입력·출력 장치와 Attention 설정 검사를 통과했고, 이번 단일 이미지와 질문, BF16·SDPA 및 토큰 제한 조건에서 offload 없이 전체 모델 CUDA 추론에 성공했다. SDPA 내부에서 선택된 GPU 커널은 미확인이다.

실제 생성 응답은 다음과 같다.

> 이 이미지에는 마드리드의 전기 버스가 주차되어 있고, 사람들이 주변을 걷고 있습니다. 버스에는 'CERO EMISSIONES'라는 문구와 함께 전기 버스를 사용하는 것이 환경 친화적인 방법임을 나타냅니다.

한국어 응답 생성에 성공했다. 마드리드, 전기 버스 등의 설명이 실제 이미지와 일치하는지는 검증하지 않았다. 생성 토큰은 설정 상한인 64개에 도달했다. JSON에는 종료 사유와 EOS 토큰 포함 여부가 기록되지 않아 실제 종료 이유는 미확인이다.

최대 Allocated는 PyTorch CUDA Allocator가 Tensor에 할당한 메모리의 최댓값이며, 최대 Reserved는 해당 Allocator가 확보한 메모리의 최댓값이다. 두 값의 측정 범위는 Jetson 전체 공유 RAM 사용량과 다르다. 이번 실행에서 TTFT, Tokens/sec, 실행 시간, 전체 RAM·Swap 사용량 및 전력은 측정하지 않았다.

### 검증 상태 및 한계

| 항목 | 상태 |
| --- | --- |
| 고정 SHA, 파일 목록 및 크기 조회 | 완료 |
| 다운로드 및 최초 추론 코드 작성 | 완료 |
| Python 3.10 구문·컴파일 정적 검사, 공식 메타데이터와 코드·문서 대조 | PASS |
| 모델 다운로드 및 필수 파일 존재·크기 검사 | 완료 / PASS |
| 가중치 SHA-256 검사 실행 결과 | PASS (사용자 제공 다운로드 터미널 출력) |
| 전체 BF16 모델 CUDA 로딩 및 추론 (이번 입력·설정) | PASS |
| 실제 이미지 토큰 수, 응답 및 CUDA 메모리 기록 | 완료 |
| 응답 사실성 및 생성 종료 이유 | 미확인 |
| 성능 및 시스템 자원 측정 | 미측정 |

이번 결과는 단일 이미지 기능 검증이며, 다른 이미지 해상도·문맥 길이·생성 길이에서의 실행 가능성은 미검증이다. 입력·생성 토큰 수가 증가하거나 시스템 가용 RAM이 감소하면 8GB 공유 RAM에서 모델 로딩 또는 생성 도중 CUDA OOM이나 시스템 메모리 부족이 발생할 수 있다. 시스템 OOM으로 프로세스가 강제 종료될 경우 JSON 결과를 기록하지 못할 수 있다. 저장 공간, 원격 서버 연결 및 다른 모델의 SDPA 실행 호환성도 후속 실험에서 고려해야 한다.

## Lab 05-C. 이미지 질의응답 CLI

**상태 · 완료 (CLI 구현, 입력 오류 검사 및 실제 GPU 기능 검증 완료)**

프로젝트 내부의 이미지 한 장과 자연어 질문을 입력받아 Jetson에서 답변을 생성하는 CLI를 구현했다. [공통 추론 코드](../../../src/vlm/inference.py)를 [이미지 질의응답 CLI](../../../src/vlm/inference_cli.py)와 기존 [기능 검증 스크립트](../../../src/vlm/smoke_test.py)에서 호출한다. Lab 05-B의 고정 리비전, `.venv-vlm` 및 라이브러리 버전 제약, 오프라인 실행, 전체 `cuda:0` BF16 배치, SDPA와 Greedy decoding 조건을 유지하며 CPU/Disk offload를 허용하지 않는다.

### 실행 방법

2026년 12월 18일 실제 기능 검증에서 기록된 실행 디렉터리는 `/home/linux/jetson-edge-ai-lab`이며, 각 JSON의 `command`에 저장된 명령은 다음과 같다.

```bash
./.venv-vlm/bin/python -B src/vlm/inference_cli.py --image .cache/samples/bus.jpg --question "이미지에 어떤 차량이 있나요?"
./.venv-vlm/bin/python -B src/vlm/inference_cli.py --image .cache/samples/bus.jpg --question "이미지에서 보이는 차량 종류만 한 단어로 답하세요. 도시나 동력 방식은 추측하지 마세요."
./.venv-vlm/bin/python -B src/vlm/inference_cli.py --image .cache/samples/test.jpg --question "사진에서 가장 두드러지는 물체가 무엇인지 한국어로 짧게 답하세요."
```

- `--image`는 현재 작업 디렉터리 기준 상대 경로 또는 프로젝트 내부 절대 경로를 받는다. 실제 경로(`resolve()`)가 프로젝트 내부인지 확인하고, 파일 존재 여부와 RGB 변환 가능 여부 및 공백만 있는 질문을 모델 로딩 전에 검사한다.
- 이미지 토큰 최대 256개, 신규 생성 토큰 최대 64개를 사용한다. 실제 Patch/Merge 크기, 픽셀 제한, 이미지 Grid, 이미지·전체 입력·생성 토큰 수를 기록하고 기존 토큰 수 및 GPU 장치 검사를 적용한다.
- 답변과 실행별 `results/vlm/inference/run-*/result.json` 경로를 출력한다. JSON에는 실행 명령, 모델 리비전, 이미지 경로·크기·SHA-256, 질문, 라이브러리 버전, 장치·dtype·Attention 검증, 실행 조건, 토큰 수, CUDA 최대 Allocated/Reserved 및 응답을 실행 단계에 따라 기록한다. 입력 검사나 추론 중 Python 예외가 발생하면 실패 단계 및 오류를 기록하고 0이 아닌 종료 코드로 종료한다. 기존 Lab 05-B 실행 명령과 결과 디렉터리는 동일하다.

### 생성 종료 조건 기록

로드한 모델의 생성 설정에서 EOS ID를 읽어 `generate()`에 명시적으로 전달한다. 신규 출력 토큰 ID 전체(`generated_token_ids`)를 특수 토큰 제거 전에 저장하고 `eos_token_ids`, `last_token_id`, `eos_reached`, `token_limit_reached`를 기록한다. 단일 이미지·Greedy decoding 조건에서 마지막 신규 토큰의 EOS 여부와 생성 토큰 수의 상한 도달 여부로 `finish_reason`을 판별한다.

| EOS 도달 | 생성 토큰 상한 도달 | `finish_reason` |
| --- | --- | --- |
| 예 | 아니요 | `eos` |
| 아니요 | 예 | `max_new_tokens` |
| 예 | 예 | `eos_at_token_limit` |
| 아니요 | 아니요 | `unknown` |

`eos_at_token_limit`은 두 종료 조건이 모두 충족되었음을 뜻한다. 어느 조건이 먼저 종료시켰는지는 미확인이다. 과거 Lab 05-B의 결과도 종료 사유 미확인 상태로 유지한다.

### 사전 검증 결과

기존 `.venv-vlm/bin/python -B`로 변경된 Python 파일 3개를 메모리에서 컴파일했으며 CLI 및 기존 기능 검증 스크립트의 `--help`를 실행했다. 입력 오류 검사는 동일한 CLI에서 `--image`와 `--question`을 바꾸어 실행했다.

| 검증 항목 | 결과 |
| --- | --- |
| Python 구문 및 컴파일 검사 / CLI 도움말 | PASS |
| `git diff --check` 및 신규 파일 공백 검사 | PASS |
| 빈 질문, 존재하지 않는 이미지, 디렉터리 입력 | PASS (종료 코드 1, 사전 확인 실패 기록) |
| 프로젝트 외부 경로와 외부를 가리키는 심볼릭 링크 | PASS (종료 코드 1, 사전 확인 실패 기록) |
| 이미지가 아닌 파일 입력 (`requirements/vlm-jetson.txt`) | PASS (종료 코드 1, 사전 확인 실패 기록) |
| 오류 실행별 신규 JSON 생성 및 기존 결과 보존 | PASS (실패 결과 6개 확인) |
| 실제 GPU 추론 및 토큰·종료 조건 기록 | 후속 실제 기능 검증에서 PASS (아래 결과 참조) |
| 공통 추론 코드 적용 후 기존 Lab 05-B 기능 검증 스크립트 재실행 | 미확인 |

입력 오류 6건은 모델 로딩 단계에 진입하기 전에 실패했다.

### 실제 GPU 기능 검증 결과

세 실행의 `result.json`에서 동일한 모델·리비전과 다음 실행 조건 및 실제 장치 정보를 확인했다. 모델은 `Qwen/Qwen3-VL-2B-Instruct`, 리비전은 `89644892e4d85e24eaac8bacfd4f463576704203`이며 Lab 05-B에서 다운로드한 로컬 스냅샷을 사용했다.

| 항목 | 세 실행 공통 조건 및 확인 결과 |
| --- | --- |
| GPU / CUDA 빌드 / 네이티브 BF16 지원 | Orin / 12.6 / True |
| PyTorch / Torchvision | 2.8.0 / 0.23.0 |
| Transformers / Accelerate | 4.57.6 / 1.11.0 |
| huggingface-hub / Safetensors | 0.36.0 / 0.7.0 |
| Tokenizers / Pillow | 0.22.2 / 11.3.0 |
| 전체 파라미터 장치 / dtype | `cuda:0` / `torch.bfloat16` |
| Buffer 장치 / Device Map | `cuda:0` / `{"": "cuda:0"}` |
| Vision / Text Attention | `sdpa` / `sdpa` |
| 입력 Tensor | 모두 `cuda:0`, `pixel_values`는 `torch.bfloat16`, 나머지는 `torch.int64` |
| 출력 Tensor 장치 | `cuda:0` |
| 배치 / offload / 로컬 전용 | 1 / `offload=False` / `local_files_only=True` |
| 이미지 토큰 상한 / 전처리 픽셀 범위 | 256 / 65,536~262,144 (Patch 16, Merge 2, 토큰당 1,024픽셀) |
| 신규 생성 토큰 상한 / 생성 방식 | 64 / Greedy decoding (`do_sample=False`, `num_beams=1`) |
| KV Cache | `use_cache=True` |

위 실행 명령의 순서대로 결과를 정리했다. 전체 입력 토큰은 이미지 토큰을 포함하며 신규 생성 토큰은 EOS를 포함한다.

| 항목 | 첫 번째 bus | 두 번째 bus | test |
| --- | --- | --- | --- |
| 실행 시작 시각 (UTC) | 2026-12-18 05:15:26.928610 | 2026-12-18 05:19:30.006567 | 2026-12-18 05:22:49.904543 |
| 이미지 경로 | `.cache/samples/bus.jpg` | `.cache/samples/bus.jpg` | `.cache/samples/test.jpg` |
| 이미지 크기 (W×H) | 810×1080 | 810×1080 | 678×452 |
| `image_grid_thw` | `[[1, 36, 26]]` | `[[1, 36, 26]]` | `[[1, 26, 38]]` |
| 이미지 토큰 (상한 256) | 234 | 234 | 247 |
| 전체 입력 토큰 | 256 | 276 | 279 |
| 신규 생성 토큰 (상한 64) | 31 | 4 | 19 |
| 마지막 토큰 ID | 151645 | 151645 | 151645 |
| `eos_reached` / `token_limit_reached` | True / False | True / False | True / False |
| `finish_reason` | `eos` | `eos` | `eos` |
| CUDA 최대 Allocated (bytes) | 4,318,168,576 | 4,322,482,176 | 4,324,110,848 |
| CUDA 최대 Reserved (bytes) | 4,383,047,680 | 4,359,979,008 | 4,364,173,312 |
| 최종 단계 / 상태 | 생성 / PASS | 생성 / PASS | 생성 / PASS |
| 결과 JSON (로컬) | [run-ipif20ri/result.json](../../../results/vlm/inference/run-ipif20ri/result.json) | [run-c4l1pmo1/result.json](../../../results/vlm/inference/run-c4l1pmo1/result.json) | [run-gdt4_0pc/result.json](../../../results/vlm/inference/run-gdt4_0pc/result.json) |

세 실행 모두 전체 파라미터·Buffer·입력·출력의 CUDA 배치와 BF16 모델, Vision/Text SDPA 설정이 확인되었다. 이미지 및 신규 생성 토큰 수가 각각의 상한 이내였고, 마지막 신규 토큰 ID 151645는 기록된 EOS ID 목록 `[151645, 151643]`에 포함된다. 세 결과 JSON의 저장을 확인했다. 이미지와 결과 파일은 프로젝트 로컬의 `.cache/` 및 `results/`에 저장되며 기존 `.gitignore`로 Git 추적 대상에서 제외된다.

### 생성 응답 및 평가

실행 `PASS`는 GPU 추론 및 결과 기록에 대한 기능 검증 상태다. 아래 응답의 사실성과 질문 지시 준수 여부는 별도로 평가했다.

| 실행 | 실제 응답 | 응답 평가 |
| --- | --- | --- |
| 첫 번째 bus | 이미지에 있는 차량은 전기 버스입니다. 이는 마드리드에서 운행 중인 전기 버스입니다. | 도시(마드리드)와 동력 방식(전기)의 사실성 미검증 |
| 두 번째 bus | 전기차 | 동력 방식을 추측하지 말라는 지시에도 동력 방식을 답해 지시 미준수 |
| test | 사진에서 가장 두드러지는 물체는 녹색 버스입니다. | 사용자가 실제 이미지의 물체가 녹색 마을버스였다고 확인했다. 사용자 확인을 근거로 색상과 차량 종류가 일치한다고 판단했으며 자동 정확도 평가는 수행하지 않았다. |

### 검증 범위 및 한계

이번 결과는 이미지 두 장과 질문 세 건에서 수행한 기능 검증이다. 정확도 및 성능 벤치마크는 수행하지 않았다. CUDA 최대 Allocated/Reserved는 모델 로딩 직전부터 생성 종료까지 PyTorch CUDA Allocator의 메모리 통계이며 전체 시스템 공유 RAM은 별도로 측정해야 한다. TTFT, Tokens/sec, 실행 시간, 전체 RAM·Swap, GPU 사용률 및 전력은 미측정이고 SDPA 내부 GPU 커널도 미확인이다. 질문 길이와 시스템 가용 RAM에 따라 OOM이 발생할 수 있으며 시스템에서 프로세스를 강제 종료하면 JSON 기록이 누락될 수 있다.

## Lab 05-D. 모델 구조 분석

**상태 · 완료 (로컬 설정 및 구현의 정적 분석, 기존 실측 결과 대조)**

### 목적 및 조사 환경

Qwen3-VL-2B-Instruct의 이미지 처리, Vision Encoder와 LLM의 연결 구조 및 KV Cache의 역할을 분석하여 후속 성능 측정의 근거를 마련한다. Lab 05-B와 동일한 리비전 `89644892e4d85e24eaac8bacfd4f463576704203`의 로컬 스냅샷과 `.venv-vlm`에 설치된 Transformers 4.57.6을 조사했다. 설치 버전은 `.venv-vlm/lib/python3.10/site-packages/transformers-4.57.6.dist-info/METADATA`의 `Version`에서 확인했다. 모델 로딩이나 신규 GPU 추론 없이 기존 BF16·배치 1·Vision/Text SDPA 실행의 JSON 기록을 대조했다.

### 실제 모델 설정

다음 프로젝트 상대 경로의 JSON에서 설정값을 확인했다. `config.json`의 `architectures`는 `Qwen3VLForConditionalGeneration`이다.

- `models/vlm/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203/config.json`
- `models/vlm/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203/preprocessor_config.json`
- `models/vlm/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203/chat_template.json`

| 구분 | 항목 | `config.json` 설정 키 | 값 |
| --- | --- | --- | ---: |
| Vision | 공간 패치 크기 | `vision_config.patch_size` | 16 |
| Vision | 공간 병합 크기 | `vision_config.spatial_merge_size` | 2 |
| Vision | 시간축 패치 크기 | `vision_config.temporal_patch_size` | 2 |
| Vision | 레이어 수 | `vision_config.depth` | 24 |
| Vision | Hidden 크기 | `vision_config.hidden_size` | 1024 |
| Vision | FFN 중간 차원 | `vision_config.intermediate_size` | 4096 |
| Vision | Attention Head 수 | `vision_config.num_heads` | 16 |
| Vision | 입력 채널 수 | `vision_config.in_channels` | 3 |
| Vision | 병합 후 출력 차원 | `vision_config.out_hidden_size` | 2048 |
| Vision | DeepStack 추출 인덱스 | `vision_config.deepstack_visual_indexes` | [5, 11, 17] |
| Text | 레이어 수 | `text_config.num_hidden_layers` | 28 |
| Text | Hidden 크기 | `text_config.hidden_size` | 2048 |
| Text | FFN 중간 차원 | `text_config.intermediate_size` | 6144 |
| Text | Attention Head 수 | `text_config.num_attention_heads` | 16 |
| Text | KV Head 수 | `text_config.num_key_value_heads` | 8 |
| Text | Head 차원 | `text_config.head_dim` | 128 |
| Text | KV Cache | `text_config.use_cache` | true |
| Text | 최대 위치 임베딩 설정 | `text_config.max_position_embeddings` | 262144 |

Vision의 Head 차원은 별도 JSON 키가 없으며 `Qwen3VLVisionAttention.__init__()`의 계산식 `1024 ÷ 16 = 64`로 확인했다. Text는 Query Head 16개가 KV Head 8개를 사용하는 GQA(Grouped Query Attention) 구조다. `max_position_embeddings=262144`는 모델 설정값이며, Jetson에서 해당 문맥 길이의 실행 가능성은 미검증이다.

### 이미지 처리 및 LLM 연결

일반적으로 VLM은 이미지를 특징 벡터로 변환하고 질문과 함께 LLM에 전달하여 답변을 생성한다. 조사한 모델의 처리 흐름은 이미지 전처리 → Vision Encoder → Patch Merger → LLM 입력 결합 → Prefill → Decoding 순서이며, 다음은 설치된 구현에서 확인한 내용이다.

| 단계 | 이 모델의 구현 |
| --- | --- |
| 이미지 전처리 | `preprocessor_config.json`의 `image_processor_type=Qwen2VLImageProcessorFast`, `patch_size=16`, `merge_size=2`, `temporal_patch_size=2`를 사용한다. `smart_resize()`는 종횡비를 최대한 유지하고 높이·너비를 32의 배수로 조절한다. Lab 05-B·C는 픽셀 범위를 65,536~262,144로 제한했다. |
| 패치화 | RGB 정규화 후 단일 이미지의 시간축을 복제하여 크기 2를 맞추고, 패치를 평탄화한다. 패치당 입력 차원은 `3 × 2 × 16 × 16 = 1536`이다. |
| Vision Encoder | `Qwen3VLVisionPatchEmbed`의 Conv3d가 패치를 1024차원으로 변환한다. 위치 임베딩과 Vision RoPE를 적용하고 24개 `Qwen3VLVisionBlock`의 비인과적 Self-Attention과 FFN으로 특징을 추출한다. |
| Patch Merger | `Qwen3VLVisionPatchMerger`가 인접한 2×2 패치의 특징을 4096차원으로 묶어 MLP로 2048차원까지 투영한다. 병합 후 토큰 수는 병합 전 패치 수의 1/4이다. |
| LLM 입력 결합 | Chat Template의 `<\|image_pad\|>`를 병합 후 토큰 수만큼 확장한다. `image_token_id=151655`인 위치의 텍스트 임베딩을 이미지 특징으로 교체하는 `masked_scatter()`를 사용한다. 2048차원 멀티모달 입력에 Interleaved MRoPE를 적용하고 Text Decoder의 Causal Self-Attention으로 처리한다. |

Text의 위치 정보는 `text_config.rope_scaling.mrope_interleaved=true` 및 `text_config.rope_scaling.mrope_section=[24,20,20]` 설정과 `Qwen3VLModel.get_rope_index()`, `Qwen3VLTextRotaryEmbedding` 구현에서 확인했다.

설치된 구현의 근거 파일 및 클래스·함수는 다음과 같다. 경로는 프로젝트 루트 기준이다.

- `.venv-vlm/lib/python3.10/site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py`의 `smart_resize()`
- `.venv-vlm/lib/python3.10/site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl_fast.py`의 `Qwen2VLImageProcessorFast._preprocess()`
- `.venv-vlm/lib/python3.10/site-packages/transformers/models/qwen3_vl/processing_qwen3_vl.py`의 `Qwen3VLProcessor.__call__()`
- `.venv-vlm/lib/python3.10/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py`의 `Qwen3VLVisionPatchEmbed`, `Qwen3VLVisionAttention`, `Qwen3VLVisionModel.forward()`, `Qwen3VLVisionPatchMerger`, `Qwen3VLModel.get_image_features()`, `get_placeholder_mask()`, `forward()`, `get_rope_index()`, `Qwen3VLTextRotaryEmbedding`
- `src/vlm/inference.py`의 `run_inference()`

### DeepStack 연결 구조

최종 Vision 특징은 LLM 입력 임베딩에 사용하고, `vision_config.deepstack_visual_indexes=[5,11,17]`로 지정된 중간 특징은 별도의 Patch Merger를 거쳐 초기 Text Decoder 레이어에 추가로 전달한다.

| Vision 레이어 인덱스 (0부터 시작) | Vision 특징 추출 시점 | LLM 특징 추가 시점 |
| ---: | --- | --- |
| 5 | 6번째 레이어 실행 후 | 1번째 레이어 실행 후 |
| 11 | 12번째 레이어 실행 후 | 2번째 레이어 실행 후 |
| 17 | 18번째 레이어 실행 후 | 3번째 레이어 실행 후 |

`Qwen3VLTextModel._deepstack_process()`는 이미지 토큰 위치의 Hidden State에 해당 Vision 특징을 원소별로 더하며 시퀀스 길이를 유지한다. 근거는 `.venv-vlm/lib/python3.10/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py`의 `Qwen3VLVisionModel.deepstack_merger_list`, `Qwen3VLVisionModel.forward()`, `Qwen3VLTextModel.forward()`, `_deepstack_process()`이다.

### Prefill·Decoding·KV Cache

| 단계 | 역할 및 설치된 구현 |
| --- | --- |
| Prefill | 이미지와 텍스트를 포함한 전체 입력을 28개 Text Decoder 레이어에서 처리하고 각 레이어의 Key·Value를 캐시한다. 마지막 입력 위치의 logits로 첫 생성 토큰을 선택한다. |
| Decoding | 이전 KV Cache와 새 토큰을 이용해 다음 토큰을 자기회귀 방식으로 생성한다. Lab 05-B·C는 `do_sample=False`, `num_beams=1`, `use_cache=True`로 Greedy decoding을 사용했다. |
| KV Cache | `Qwen3VLTextAttention.forward()`의 `past_key_values.update()`에서 레이어별 Key·Value를 저장하고 재사용한다. 설치된 코드의 기본 경로는 `DynamicCache`이며 `DynamicLayer.update()`에서 새 K·V를 기존 캐시에 연결한다. |

조사한 일반적인 캐시 기반 생성 경로에서는 `Qwen3VLForConditionalGeneration.prepare_inputs_for_generation()`이 Prefill 이후 `cache_position[0] != 0`일 때 `pixel_values`를 `None`으로 설정하므로 이후 토큰 생성에서 Vision Encoder를 재실행하지 않는다. 이는 소스의 실행 경로를 정적으로 확인한 결과이며 실제 호출 횟수와 실행 중 캐시 클래스는 직접 관측하지 않았다.

BF16·배치 크기 1에서 캐시된 토큰당 순수 K/V 텐서 데이터 크기는 `28 레이어 × 2(K,V) × 8 KV Head × 128 Head 차원 × 2 bytes = 114,688 bytes = 112 KiB`로 계산된다. 이는 실제 할당량이나 최대 CUDA 메모리 사용량의 측정값이 아니며 Allocator 오버헤드 및 기타 임시 텐서의 메모리는 별도다.

구현 근거는 다음과 같다.

- `.venv-vlm/lib/python3.10/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py`의 `Qwen3VLTextModel.forward()`, `Qwen3VLTextAttention.forward()`, `Qwen3VLForConditionalGeneration.forward()`, `prepare_inputs_for_generation()`
- `.venv-vlm/lib/python3.10/site-packages/transformers/generation/utils.py`의 `GenerationMixin._prepare_cache_for_generation()`, `_cache_dependant_input_preparation()`, `_sample()`
- `.venv-vlm/lib/python3.10/site-packages/transformers/cache_utils.py`의 `DynamicCache`, `DynamicLayer.update()`

### 기존 실측 결과와 구조 대조

| 항목 | bus.jpg | test.jpg |
| --- | --- | --- |
| 원본 해상도 (W×H, 기록값) | 810×1080 | 678×452 |
| 전처리 해상도 (W×H, 계산값) | 416×576 | 608×416 |
| `image_grid_thw` (실측) | [1, 36, 26] | [1, 26, 38] |
| `pixel_values.shape` (실측) | [936, 1536] | [988, 1536] |
| 병합 전 패치 수 (계산) | 1 × 36 × 26 = 936 | 1 × 26 × 38 = 988 |
| 병합 후 이미지 토큰 (계산 및 실측 일치) | 936 ÷ 2² = 234 | 988 ÷ 2² = 247 |
| 병합 후 특징 형태 (구조상 예상값) | [234, 2048] | [247, 2048] |

이미지 토큰은 `image_grid_thw`의 세 차원을 곱한 뒤 `spatial_merge_size²`로 나눈 값이다. 전처리 해상도는 원본 크기와 기존 픽셀 제한을 `smart_resize()`의 계산식에 대입하여 구했다. 병합 후 특징 형태는 `Qwen3VLVisionPatchMerger`의 출력 차원 및 토큰 수에 따른 예상값으로, 내부 Tensor를 직접 관측하지 않았다.

| 기존 실행 | 이미지 토큰 | 전체 입력 토큰 | 신규 생성 토큰 | 결과 JSON (프로젝트 상대 경로) |
| --- | ---: | ---: | ---: | --- |
| 05-B bus | 234 | 266 | 64 | [`results/vlm/smoke_test/run-4xbaxi2g/result.json`](../../../results/vlm/smoke_test/run-4xbaxi2g/result.json) |
| 05-C 첫 번째 bus | 234 | 256 | 31 | [`results/vlm/inference/run-ipif20ri/result.json`](../../../results/vlm/inference/run-ipif20ri/result.json) |
| 05-C 두 번째 bus | 234 | 276 | 4 | [`results/vlm/inference/run-c4l1pmo1/result.json`](../../../results/vlm/inference/run-c4l1pmo1/result.json) |
| 05-C test | 247 | 279 | 19 | [`results/vlm/inference/run-gdt4_0pc/result.json`](../../../results/vlm/inference/run-gdt4_0pc/result.json) |

전체 입력 토큰(`prompt_tokens`)은 이미지 토큰(`image_tokens`), 질문 및 Chat Template의 특수 토큰을 포함한다. 신규 생성 토큰(`generated_tokens`)은 입력 시퀀스 이후 생성된 토큰 ID 수이며 EOS가 생성된 경우 이를 포함한다. Lab 05-B의 EOS 여부와 정확한 생성 종료 사유는 미확인 상태로 유지한다. 집계 근거는 `src/vlm/inference.py`의 `run_inference()`와 위 결과 JSON이다.

### 검증 결과 및 한계

프로젝트 루트에서 `cat`, `rg`, `nl`로 설정과 소스를 조회하고, `./.venv-vlm/bin/python -I -B -S`에서 Python 표준 라이브러리 `json`, `math`, `pathlib`를 사용해 기존 결과 JSON 4건의 리비전·패치 격자·입력 형태·토큰 수를 계산식과 대조했다. 모델 설정과 설치 구현, 패치/병합 계산 및 기존 실측값의 일치 여부는 PASS다.

실제 중간 Tensor, 실행 중 캐시 클래스, Vision Encoder 호출 횟수, SDPA 내부 GPU 커널, 단계별 시간·메모리 및 병목은 미측정이다. 기존 CUDA 최대 Allocated/Reserved는 모델 로딩부터 생성 종료까지의 최대값으로, 단계별 메모리 분석에는 추가 측정이 필요하다. 이미지 해상도나 입력·생성 길이가 증가하면 활성값 및 KV Cache에 필요한 메모리가 증가할 수 있으며 Jetson의 8GB 공유 RAM에서 OOM 가능성이 있다. 실제 실행 가능한 문맥 길이와 병목은 후속 Lab 05-E~F에서 검증한다.

## Lab 05-E. 기준 성능 측정

**상태 · 완료 (고정 조건 GPU 측정 및 결과 검증)**

### 실험 목적 및 실행 조건

Lab 05-D에서 분석한 추론 경로의 요청 지연 시간, TTFT(Time to First Token), Decode Tokens/sec와 공유 RAM 및 GPU 활동을 기록한다. 기존 [공통 추론 코드](../../../src/vlm/inference.py)의 모델 로딩, 입력 전처리, 생성 및 검증을 분리하여 [벤치마크](../../../src/vlm/benchmark.py)에서 재사용한다. 기존 CLI와 기능 검증 스크립트의 단일 요청 호출 방식은 유지한다.

- Jetson Orin Nano Super 8GB, 기존 `.venv-vlm` 환경, PyTorch 2.8.0 및 Transformers 4.57.6을 사용한다.
- Qwen/Qwen3-VL-2B-Instruct의 고정 리비전 `89644892e4d85e24eaac8bacfd4f463576704203`을 오프라인으로 로딩한다.
- 전체 `cuda:0`, BF16, Vision/Text SDPA, 배치 1, 이미지 최대 256토큰, 신규 생성 최대 64토큰, Greedy decoding 및 KV Cache 사용 조건을 유지한다. CPU/Disk offload는 허용하지 않는다.
- `.cache/samples/bus.jpg`와 기존 [smoke_test.py](../../../src/vlm/smoke_test.py)의 고정 질문(이 이미지에 어떤 내용이 보이는지 한국어로 간단히 설명해 주세요.)을 사용한다.
- 모델 및 프로세서를 한 번 로딩하고 동일 프로세스에서 Warm-up 1회, 측정 3회를 순차 실행한다. 실험 조건으로 다른 GPU 작업과의 동시 실행을 피한다. 실제 측정 당시 GPU 독점 여부는 결과 파일에서 확인할 수 없다.
- 각 요청은 새로운 전처리 Tensor와 `generate()` 내부 KV Cache를 사용한다. 요청 함수가 반환되면 입력·출력 Tensor에 대한 지역 참조가 해제되고 CPU 자료만 결과에 남는다. 요청 간 KV Cache를 전달하지 않으며 `empty_cache()`를 호출하지 않는다.

일반 SSH 터미널에서 프로젝트 루트를 기준으로 실행한다. 추가 의존성은 없다.

```bash
./.venv-vlm/bin/python -B src/vlm/benchmark.py --warmup 1 --runs 3
```

### 시간 측정 방법

모든 경과 시간 및 구간 식별에 `time.perf_counter_ns()`를 사용한다. UTC와 monotonic 시각의 기준점을 결과에 저장한다. CUDA 작업의 비동기 실행을 고려하여 모델 로딩, 요청 시작 전, 입력 전송 완료 및 생성 반환 후에 `torch.cuda.synchronize()`로 완료를 확인한다.

| 지표 | 시작 | 종료 |
| --- | --- | --- |
| 모델 로딩 | 모델 `from_pretrained()` 직전 | `eval()` 및 CUDA 동기화 완료 |
| 프로세서 로딩 | 프로세서 `from_pretrained()` 직전 | 반환 및 CUDA 동기화 완료 |
| 전체 로딩 | 모델 로딩 시작 | 프로세서 로딩 완료 (중간 모델 검증 포함) |
| `preprocess_s` | 사전 로딩된 RGB 이미지와 질문의 Processor 처리 시작 | Chat Template, Processor 및 토큰 제한 검사 완료 |
| `gpu_transfer_s` | 전처리 완료 | 입력 GPU 전송·장치 검사·CUDA 동기화 완료 |
| `request_s` | 전처리 시작 | 응답 문자열 변환 및 검증 완료 |
| `ttft_s` | 전처리 시작 | 첫 신규 생성 토큰 ID의 CPU 관측 |
| `generate_s` | `generate()` 호출 직전 | 반환 및 CUDA 동기화 완료 |
| `decode_s` | 첫 신규 토큰 ID 관측 | 마지막 신규 토큰 ID 관측 |
| `response_processing_s` | 생성 후 CUDA 동기화 완료 | 토큰 ID 수집·종료 판정·문자열 변환 및 검증 완료 |
| `after_generate_return_s` | `generate()` 반환 직후 | 응답 처리 완료 (반환 후 CUDA 동기화 포함) |

라이브러리 import, CUDA 초기화 및 파일 확인은 모델 로딩 시간에서 제외한다. 이미지 파일 읽기·RGB 변환·SHA-256 검사, 결과 파일 저장과 콘솔 출력은 요청 시간에서 제외한다.

TTFT는 이미지·텍스트 전처리, 입력 GPU 전송, 생성 준비, Vision Encoder·Patch Merger·DeepStack, 멀티모달 임베딩 결합, LLM Prefill·KV Cache 구성, Greedy 토큰 선택 및 첫 토큰의 CPU 전달을 포함한다. 최종 응답 문자열이 준비되는 시점은 요청 종료 시점이며 첫 토큰 ID 관측 시점과 다를 수 있다.

설치된 Transformers 4.57.6의 `generation/utils.py`에서 `generate()`가 초기 프롬프트를 `streamer.put(input_ids.cpu())`로 전달하고, `_sample()`이 Greedy 토큰 선택 및 시퀀스 추가 후 `streamer.put(next_tokens.cpu())`를 호출하는 순서를 확인했다. Streamer는 초기 프롬프트 호출을 건너뛰고 신규 토큰의 첫·마지막 시각 및 개수만 기록한다. 기존 EOS 및 토큰 상한 종료 처리와 `generate()` 반환 경로를 사용하며 Streamer 관측 수를 반환된 신규 토큰 수와 대조한다.

Decode Tokens/sec는 `(N - 1) / decode_s`로 계산한다. `N`은 EOS가 생성되었을 경우 EOS를 포함하는 전체 신규 토큰 수다. 첫 토큰 이후 생성된 토큰이 없는 `N <= 1`의 경우 Decode 시간과 Tokens/sec는 JSON `null`이다. 생성 토큰이 없으면 TTFT도 `null`이며 기존 응답 검증에 따라 실패한다. 누락되거나 0 이하인 시간 차이는 `null`로 기록하며 유효한 다중 토큰 Decode 시간이 없으면 실패한다.

모든 시간 지표는 자원 수집을 요청하고 생성 중 Streamer를 사용한 계측 환경에서 얻는 값이다. 신규 토큰마다 발생하는 CPU 복사·동기화 대기와 Python 콜백, 자원 수집 스레드 및 로그 기록의 오버헤드가 포함될 수 있다. 미계측 성능과의 차이는 미확인이다.

### 메모리 및 GPU 활동 기록

모델 로딩과 각 요청 직전 CUDA Allocator 피크 통계를 초기화하고 구간 전후의 현재 Allocated/Reserved, 최대 Allocated/Reserved를 byte 단위로 기록한다. 요청 종료 후 현재값은 지역 Tensor 참조가 해제된 이후이며 최대값은 해당 구간 내 Allocator가 추적한 피크다.

별도 스레드에서 약 200ms 간격으로 `/proc/self/status`의 VmRSS·VmHWM과 `/proc/meminfo`의 MemAvailable·SwapTotal·SwapFree를 읽는다. Swap 사용량은 SwapTotal에서 SwapFree를 뺀 값이다. 전체 표본에는 UTC 및 monotonic 시각이 기록되고 각 구간에 표본 수, 실제 수신 간격, RSS·Swap 최대 관측값 및 MemAvailable 최소 관측값을 집계한다. VmHWM은 프로세스 생존 기간의 RSS High-water Mark다. 주기적 표본의 극값 사이에 관측하지 못한 순간 피크가 있을 수 있다. Jetson의 CPU/GPU 공유 RAM 특성상 CUDA Allocated/Reserved, RSS, 시스템 RAM 사용량은 단순 합산하지 않는다.

기존 `tegrastats --interval 200`을 일반 사용자 권한의 자식 프로세스로 시작하고 별도 스레드로 stdout을 지속 수집한다. 로그 각 행에 UTC와 monotonic 수신 시각을 부여한다. 모델 로딩 및 각 요청의 시작·종료 시각에 따라 `GR3D_FREQ` 표본을 선택하여 정상 파싱된 표본 수, 평균·최대 관측값 및 파싱 실패 수를 기록한다. 실행 불가, 비정상 종료 또는 유효 표본 부재는 오류 기록 및 `null`로 표현한다. 표본 수신 시각과 GPU의 실제 표본 시각 사이에 지연이 있을 수 있다. 종료·예외·인터럽트 시 직접 시작한 자식 프로세스와 수집 스레드를 정리한다.

### 결과 저장 및 집계

`results/vlm/benchmark/run-*/`에 실행별 신규 디렉터리를 생성한다.

| 파일 | 내용 |
| --- | --- |
| `result.json` | 실행 조건·버전·장치 검증, 로딩 시간, 요청별 시간·메모리·토큰 ID·종료 사유·응답·오류 및 요약 |
| `resource_samples.csv` | 시각별 RSS·VmHWM·MemAvailable·시스템 Swap 표본 |
| `tegrastats.log` | 수신 시각을 추가한 전체 tegrastats 로그 |

요약 통계의 평균·최소·최대는 성공한 측정 요청만 집계하며 Warm-up과 실패 요청은 제외한다. 유효 실행 수와 지표별 유효 값 개수를 기록한다. 실행 중 예외가 발생하면 오류를 기록한 후 후속 요청을 중단한다. 입력 및 생성 길이가 달라지면 Prefill 시간, Decode 시간 및 KV Cache 요구량에 영향을 줄 수 있으므로 실제 토큰 수와 종료 사유를 확인하여 해석한다.

### 실행 전 검증 기록

| 사전 검증 항목 | 결과 |
| --- | --- |
| Python 3.10 메모리 내 구문 검사 (VLM Python 파일 5개) | PASS |
| 벤치마크, 기존 CLI 및 smoke_test의 `--help` | PASS |
| 잘못된 반복 횟수 및 미정의 옵션의 조기 실패 | PASS (종료 코드 2) |
| 합성 입력의 프롬프트 제외, 토큰 시각·수 집계 및 반환 토큰 수 불일치 검사 | PASS |
| 합성 시간 계산, 0/1토큰 및 유효하지 않은 Decode 시간의 `null` 처리 | PASS |
| GPU 로그 파싱, 표본 부재·구간 필터·자원 통계 및 실패/Warm-up 제외 집계 | PASS |
| 결과 디렉터리 Git 제외 및 변경·신규 파일 공백 검사 | PASS |

검사는 `.venv-vlm/bin/python -I -B -S`의 표준 라이브러리 및 CPU 합성 객체로 수행했다. 검사 기록은 [validation.json](../../../results/vlm/benchmark/check-ypxuzeq5/validation.json)에 저장했다. 이 사전 검증에서는 실제 PyTorch 모델 로딩, GPU 추론 및 신규 tegrastats 수집을 수행하지 않았다.

### 실제 GPU 측정 결과

실행 시작 시각은 `2026-12-18T06:17:35.019613+00:00`(UTC)이며, 프로젝트 루트 `/home/linux/jetson-edge-ai-lab`에서 위 재현 명령으로 실행했다. 원본 결과 경로는 `results/vlm/benchmark/run-d_22rnmd/`이다.

- [result.json](../../../results/vlm/benchmark/run-d_22rnmd/result.json)
- [resource_samples.csv](../../../results/vlm/benchmark/run-d_22rnmd/resource_samples.csv)
- [tegrastats.log](../../../results/vlm/benchmark/run-d_22rnmd/tegrastats.log)

| 항목 | 실제 기록 |
| --- | --- |
| GPU / CUDA 빌드 / 네이티브 BF16 | Orin / 12.6 / True |
| PyTorch / Torchvision | 2.8.0 / 0.23.0 |
| Transformers / Accelerate | 4.57.6 / 1.11.0 |
| huggingface-hub / Safetensors | 0.36.0 / 0.7.0 |
| Tokenizers / Pillow | 0.22.2 / 11.3.0 |
| 파라미터 / Buffer 장치, Device Map | `cuda:0` / `cuda:0`, `{"": "cuda:0"}` |
| 파라미터 dtype / Text·Vision Attention | `torch.bfloat16` / `sdpa` |
| 입력 및 출력 Tensor 장치 | 모두 `cuda:0` |
| 원본 이미지 (W×H) | `bus.jpg`, 810×1080 |
| 이미지 SHA-256 | `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63` |
| 이미지 격자 / 이미지 토큰 / 전체 입력 토큰 | `[[1, 36, 26]]` / 234 / 266 |
| Warm-up / 유효 측정 | 1회 / 3회 (시도 3회) |
| 최종 상태 | PASS |

고정 모델 리비전, BF16·배치 1·SDPA, 이미지 토큰 상한 256개, 신규 생성 토큰 상한 64개, Greedy decoding, KV Cache 사용, offload 미사용 및 로컬 전용 조건이 실제 결과와 일치한다. CUDA 장치 검증과 GPU 활동 표본으로 GPU 추론을 확인했다.

| 항목 | Warm-up | 측정 1 | 측정 2 | 측정 3 |
| --- | ---: | ---: | ---: | ---: |
| JSON 요청 인덱스 | 1 | 2 | 3 | 4 |
| 이미지 토큰 | 234 | 234 | 234 | 234 |
| 전체 입력 토큰 | 266 | 266 | 266 | 266 |
| 생성 토큰 / Streamer 관측 토큰 | 64 / 64 | 64 / 64 | 64 / 64 | 64 / 64 |
| EOS 도달 | false | false | false | false |
| 토큰 상한 도달 | true | true | true | true |
| 종료 사유 | max_new_tokens | max_new_tokens | max_new_tokens | max_new_tokens |
| 상태 | PASS | PASS | PASS | PASS |

모든 요청에서 생성 토큰 ID 64개와 Streamer 관측 수가 일치했고, 생성 토큰 ID 배열과 응답 문자열도 동일했다. 마지막 토큰 ID는 `13`이며 EOS ID(`151645`, `151643`)는 생성되지 않았다. 응답의 도시(마드리드)와 차량 동력 방식(전기)에 대한 서술은 사실성 검증을 거치지 않았다. 성능 수치와 실행 PASS는 해당 생성 조건의 성능 및 기능 검증을 의미하며 답변의 정확도는 별도 평가 대상이다. Lab 05-B~D 기록은 각 실험 당시의 기능 검증 및 구조 분석 결과로 유지한다.

### 로딩 및 요청 시간

| 로딩 지표 | 시간 (s) |
| --- | ---: |
| 모델 로딩 | 50.5746 |
| Processor 로딩 | 1.8893 |
| 전체 로딩 (중간 모델 검증 포함) | 52.4781 |

요청별 개별값과 통계는 다음과 같다. 평균·최소·최대의 표본 수는 지표마다 3개이며 Warm-up은 제외한다. 시간은 표시 단위에 맞춰 반올림했다.

| 지표 | Warm-up | 측정 1 | 측정 2 | 측정 3 | 평균 | 최소 | 최대 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 전처리 (ms) | 965.397 | 86.800 | 18.960 | 17.646 | 41.135 | 17.646 | 86.800 |
| GPU 전송 (ms) | 5.239 | 2.770 | 1.960 | 2.231 | 2.321 | 1.960 | 2.770 |
| 전체 요청 (s) | 14.4478 | 7.1669 | 6.9929 | 6.9920 | 7.0506 | 6.9920 | 7.1669 |
| TTFT (s) | 7.4412 | 0.5944 | 0.3778 | 0.3814 | 0.4512 | 0.3778 | 0.5944 |
| Generate (s) | 13.4762 | 7.0767 | 6.9714 | 6.9710 | 7.0064 | 6.9710 | 7.0767 |
| Decode (s) | 7.0046 | 6.5711 | 6.6137 | 6.6088 | 6.5979 | 6.5711 | 6.6137 |
| 응답 처리 (ms) | 0.710 | 0.507 | 0.514 | 0.649 | 0.557 | 0.507 | 0.649 |
| Generate 반환 후 처리 (ms) | 0.844 | 0.599 | 0.607 | 0.742 | 0.649 | 0.599 | 0.742 |
| Decode (tokens/s) | 8.9940 | 9.5874 | 9.5257 | 9.5327 | 9.5486 | 9.5257 | 9.5874 |

TTFT 평균은 **0.4512초**, Decode 처리량 평균은 **9.5486토큰/초**, 전체 요청 평균은 **7.0506초**다. Decode 처리량은 각 요청의 첫 토큰 이후 63개 토큰을 해당 Decode 시간으로 나눈 값의 산술평균이다. 위 시간 지표에는 서로 포함되는 구간이 있으므로 합산하지 않는다.

### 요청별 메모리 및 GPU 활동

CUDA Allocator 값은 원본 byte 값을 2²⁰으로 나눈 MiB 단위이며, 피크 통계는 구간별 초기화 이후의 값이다.

| 구간 | 시작 Allocated | 종료 Allocated | 최대 Allocated | 시작 Reserved | 종료 Reserved | 최대 Reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 모델·Processor 로딩 | 0.00 | 4059.46 | 4059.46 | 0.00 | 4102.00 | 4102.00 |
| Warm-up | 4059.46 | 4068.59 | 4122.42 | 4102.00 | 4166.00 | 4166.00 |
| 측정 1 | 4068.59 | 4068.59 | 4122.42 | 4166.00 | 4166.00 | 4166.00 |
| 측정 2 | 4068.59 | 4068.59 | 4122.42 | 4166.00 | 4166.00 | 4166.00 |
| 측정 3 | 4068.59 | 4068.59 | 4122.42 | 4166.00 | 4166.00 | 4166.00 |

Warm-up 이후 세 측정의 CUDA Allocated/Reserved 시작·종료 및 피크 값이 동일하여 해당 반복 범위에서 누적 증가가 관측되지 않았다.

| 구간 | 메모리 표본 수 | RSS 표본 최대 (MiB) | VmHWM 표본 최대 (MiB) | MemAvailable 표본 최소 (MiB) | Swap 표본 최대 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 모델·Processor 로딩 | 251 | 1663.51 | 1665.21 | 1104.76 | 937.75 |
| Warm-up | 72 | 1139.70 | 1665.21 | 455.43 | 1210.00 |
| 측정 1 | 35 | 1096.89 | 1665.21 | 480.07 | 1272.00 |
| 측정 2 | 35 | 1098.86 | 1665.21 | 557.57 | 1269.00 |
| 측정 3 | 35 | 1099.12 | 1665.21 | 556.15 | 1268.00 |

측정 구간의 MemAvailable 표본 최솟값은 **480.07 MiB**이며 Warm-up을 포함하면 **455.43 MiB**다. VmHWM은 로딩 단계의 1665.21 MiB를 유지했다. 시스템 Swap 사용량은 전체 수집 시작 시 925.25 MiB에서 측정 1 중 최대 1272.00 MiB까지 증가한 뒤 수집 마지막 표본에서 1267.50 MiB를 기록했다. 실제 Swap I/O 발생량, 해당 프로세스에 귀속되는 양 및 성능에 미친 영향은 미확인이다.

| 구간 | 유효 GPU 표본 수 | GR3D_FREQ 평균 (%) | GR3D_FREQ 표본 최대 (%) |
| --- | ---: | ---: | ---: |
| 모델·Processor 로딩 | 249 | 4.37 | 29 |
| Warm-up | 73 | 35.48 | 99 |
| 측정 1 | 34 | 60.32 | 99 |
| 측정 2 | 34 | 58.56 | 71 |
| 측정 3 | 35 | 60.94 | 78 |

전체 수집 표본은 메모리 471개, tegrastats 476개였다. 전체 로그의 GPU 사용률 파싱 실패는 0개이며 `resource_collection.errors`는 `{}`다. GPU 사용률 평균은 구간 내 유효 표본의 산술평균이다. 수신 간격의 전체 평균은 메모리 209.31ms, GPU 204.23ms이고 최대는 각각 1466.28ms, 871.19ms였다. 수집 시작 구간에서 GPU 표본이 매우 짧은 수신 간격으로 몰린 기록도 있어 약 200ms는 요청한 수집 주기로 해석한다.

### 실제 결과 검증 및 한계

| 검증 항목 | 결과 |
| --- | --- |
| 측정 3회 및 각 요청 상태 | PASS |
| 생성 토큰 ID 배열, Streamer 관측 수, EOS 및 종료 사유 | 일치 |
| 원본 타임스탬프 기반 로딩·요청 시간 재계산 및 Warm-up 제외 요약 통계 | 일치 |
| CSV·tegrastats 원본의 구간별 표본 수, 수집 간격, 극값 및 GPU 사용률 집계 | 일치 |
| GPU 사용률 파싱 및 수집 오류 기록 | 실패 0개, 오류 없음 |
| 자식 프로세스 정리 | 결과 저장 전 정리 경로 확인, 검토 당시 해당 프로세스 미관측 |

기존 결과 파일 및 계측 코드를 읽기 전용으로 대조했다. `ResourceMonitor.stop()`은 직접 시작한 tegrastats 자식 프로세스의 종료 및 회수를 처리한 뒤 결과를 저장한다. 결과 파일에 PID, 최종 종료 코드 또는 종료 신호가 남아 있지 않아 실제 종료 경로의 세부 사항은 미확인이다.

이번 기준값은 Streamer와 자원 수집이 활성화된 상태에서 단일 이미지, 짧은 입력(266토큰), 생성 상한 64토큰으로 3회 측정한 성능이다. 다른 이미지·문맥 길이·생성 길이의 성능 및 장시간 반복 안정성은 확인하지 않았다. 시스템 공유 RAM 여유 감소에 따른 OOM 및 강제 종료, 토큰 상한에 따른 응답 잘림, 표본 사이의 순간 피크 누락과 계측 오버헤드는 잠재적 위험으로 남아 있다.

## Lab 05-F. 병목 분석

**상태 · 완료 (단계별 GPU 진단 실행 및 원본 결과 검증 완료)**

Lab 05-E의 실측값을 기반으로 이미지 처리, Prefill, Decode의 시간과 메모리 비용을 비교하는 것이 목표다. 이번 분석은 저장된 결과와 계측 경계에 근거한다.

### 기존 05-E 결과 기반 1차 분석

| 구간 | 평균 시간 | 평균 전체 요청 시간 대비 비율 |
| --- | ---: | ---: |
| 전처리 | 41.135 ms | 약 0.58% |
| GPU 전송 | 2.321 ms | 약 0.03% |
| TTFT | 0.4512 s | 약 6.40% |
| Decode | 6.5979 s | 약 93.6% |

비율은 반올림 전의 구간 평균을 전체 요청 평균으로 나누어 계산했다. TTFT에는 전처리와 GPU 전송도 포함된다. 이번 조건에서는 Decode 구간이 요청 시간의 대부분을 차지하고, 전처리와 GPU 전송이 차지하는 비중은 작다. 측정 1의 TTFT(0.5944초)는 측정 2·3(0.3778초, 0.3814초)보다 길었으며 Decode 처리량은 9.5257~9.5874토큰/초 범위였다. TTFT 차이의 내부 원인은 미확인이다.

Warm-up 이후 CUDA Allocator의 누적 증가는 관측되지 않았지만 시스템 가용 공유 RAM은 최소 480.07 MiB(측정 구간)까지 감소했고 Swap 사용량도 증가했다. 이는 메모리 여유가 제한적인 상황을 보여준다. 측정 구간의 평균 GPU 사용률은 58.56~60.94%였으며, 이러한 구간별 GPU 사용률 표본만으로 연산 병목과 메모리 대역폭 병목을 판정할 수 없다.

### 단계별 진단 구현 및 실행 조건

[benchmark.py](../../../src/vlm/benchmark.py)의 `--diagnose-phases` 옵션과 [inference.py](../../../src/vlm/inference.py)의 선택적 경계 콜백을 사용한다. Lab 05-E와 동일한 고정 리비전, 오프라인 로딩, 전체 `cuda:0`, BF16, Vision/Text SDPA, 배치 1, `bus.jpg` 및 고정 질문, 이미지 토큰 상한 256개, 신규 생성 토큰 상한 64개, Greedy decoding과 KV Cache 조건을 유지한다. 기존 `generate()`의 인자, Streamer 및 EOS 처리 경로를 사용한다. 추가 의존성은 필요하지 않다.

일반 SSH 터미널에서 프로젝트 루트를 기준으로 다음 명령을 실행한다. 한 프로세스에서 모델·Processor를 한 번 로딩하고 Warm-up 1회 및 진단 측정 1회를 순차 실행한다. 옵션을 생략하면 기존 기본 측정 횟수 3회와 요청 단위 peak 측정 방식을 사용한다. `--diagnose-phases`의 기본 측정 횟수는 1회다. Hook은 진단 측정 요청에서만 등록한다.

```bash
./.venv-vlm/bin/python -B src/vlm/benchmark.py --warmup 1 --runs 1 --diagnose-phases
```

진단 결과는 `results/vlm/benchmark/diagnostic-*/`의 `result.json`, `resource_samples.csv`, `tegrastats.log`에 저장한다. 기존 `run-*/` 성능 결과는 그대로 보존하며, 진단 시간은 별도 동기화 계측 조건에서 얻은 값으로 기록한다.

### Forward 및 시간 관측 경계

| Hook 대상 | 관측 범위 |
| --- | --- |
| `model.model.visual` | Patch Embedding, Vision Blocks, DeepStack Merger, 최종 Patch Merger 전체 |
| `model.model.language_model` | Text Decoder의 Mask·RoPE 처리, Decoder Layers, KV Cache 구성·갱신, DeepStack 특징 결합, 최종 Normalization |
| `model` | 전체 모델 forward. 첫 호출에는 텍스트 임베딩, Vision 처리와 멀티모달 결합, Text Decoder, LM Head가 포함됨 |

설치된 Transformers 4.57.6 구현의 `prepare_inputs_for_generation()`은 Prefill 이후 이미지 입력을 전달하지 않는다. 생성 토큰 수가 `N`이면 Vision 1회, 전체 모델 및 Text Decoder 각각 N회(첫 forward 1회, 후속 Decode forward N−1회)를 예상한다. `N=64`인 경우 후속 Decode는 각각 63회다. 진단 시 예상 횟수와 실제 호출 횟수, 부모·자식 호출 시각 및 생성 토큰의 CPU 관측 순서를 검증한다. 첫 전체 모델과 첫 Text Decoder의 입력 형태가 실제 `prompt_tokens`(기존 bus 조건에서 266)에 해당하고 이미지 입력 및 DeepStack 특징이 연결된 경우 첫 멀티모달 forward로 판정한다. 후속 호출은 입력 길이 1 및 이미지·DeepStack 특징 입력 부재를 확인한다. Vision 입력 형태도 실제 `pixel_values` 기록과 대조한다. 관측 결과가 예상과 다르면 실패로 기록한다.

모듈 전후 hook에서 `torch.cuda.synchronize(device)` 후 `perf_counter_ns()`를 기록한다. `phase_diagnostics.forward_calls`에 입력 길이·형태, 부모 호출, 경계 인덱스와 경과 시간을 저장한다. 각 hook은 CPU 메타데이터만 기록하고 `None`을 반환한다. Tensor·출력·KV Cache 객체의 참조를 기록에 남기지 않으며, 요청 정상 반환, 예외 및 인터럽트 시 등록된 handle을 모두 제거한다.

| 요약 항목 | 시간 경계 |
| --- | --- |
| `vision_forward` | Vision 모듈 시작~종료. Patch Merger와 Vision 측 DeepStack Merger를 포함 |
| `first_model_forward` | 첫 전체 멀티모달 모델 forward 시작~종료. Vision, Text Decoder, LM Head 포함 |
| `first_text_forward` | 첫 Text Decoder forward 시작~종료. LLM 내부의 DeepStack 특징 결합 포함 |
| `generate_to_first_token_s` | `generate_start`~Streamer의 첫 신규 토큰 CPU 관측. 생성 준비, 첫 전체 모델 forward, 토큰 선택 및 CPU 전달 포함 |
| `decode_model_forwards` / `decode_text_forwards` | 후속 전체 모델 forward / Text Decoder forward의 횟수·합계·평균·최소·최대 시간 |

첫 Text Decoder forward는 Vision 처리 및 LM Head를 제외한 범위다. 첫 전체 모델 forward와 생성 시작~첫 토큰 관측을 함께 기록해 전체 멀티모달 Prefill의 계측 경계를 구분한다. 각 상위 구간은 하위 구간을 포함하며, Decode 합계는 각 그룹 안의 서로 겹치지 않는 후속 호출에 대해서만 계산한다. 중첩 구간을 합산하거나 TTFT에서 단순 차감하지 않는다. 기존 `decode_s`는 첫 토큰부터 마지막 토큰까지의 Streamer 관측 시간을 유지한다. 상위 시간에는 내부 hook의 동기화·통계 조회 및 초기화 오버헤드가 포함된다. Vision 내부의 개별 Merger 시간은 이 계측 범위에서 분리하지 않는다.

### 단계별 CUDA 메모리 통계

진단 모드에서는 로딩, Warm-up 및 측정을 통틀어 `PhaseObserver` 하나가 peak 초기화를 담당한다. Warm-up에서는 요청 전후의 관측만 수행한다. 진단 측정에는 모델 로딩 이후의 기준 메모리와 함께 CPU 전처리 완료, GPU 전송 완료, 각 모듈 forward 시작·종료, 첫 토큰 CPU 관측 직후, 생성 종료, 응답 처리 및 요청 반환의 경계를 기록한다. 모델 로딩 후와 전체 로딩 후의 값은 `loading.phase_memory`에도 저장한다.

- `boundaries`에는 각 시점의 monotonic 시각, 현재 Allocated/Reserved를 byte 단위로 저장한다.
- `segments`에는 인접한 두 경계 사이의 최대 Allocated/Reserved와 종료−시작 순증감을 기록한다. 음수 순증감도 보존한다.
- 각 경계에서 직전 구간 peak를 먼저 저장하고 다음 구간의 통계를 초기화한다. 초기화 직후의 peak와 현재값 일치 여부를 확인한다.
- `memory_span`과 모듈별 forward span은 포함되는 비중첩 구간 peak의 최댓값으로 집계한다. 모듈 사이의 처리 및 요청 반환 직전 마지막 구간을 포함한다. 진단의 `cuda_after.max_*`에도 복원한 전체 요청 peak를 기록한다.
- `peak_verified`로 구간 집계 완전성을 표시하며 경계·peak의 정합성 또는 구간 연속성을 확인하지 못하면 해당 집계 peak를 JSON `null`로 기록한다. 실패한 요청의 미완료 forward는 종료 경계와 peak를 `null`로 유지하고, 닫히지 않은 호출과 구간, 오류를 남긴다. 자원 수집은 기존 종료 경로에서 정리한다.

`phase_summary`에는 전처리, GPU 전송, Vision·LLM·첫 전체 모델 forward, 생성 시작~첫 토큰 관측 및 첫 토큰 관측 직후~생성 종료의 메모리 구간도 기록한다. 첫 토큰의 시간은 Streamer에서 관측한 시점이며 해당 메모리 경계는 동기화 후 통계를 읽은 시점이다. 생성 종료 시점에는 `generate()` 내부 KV Cache 등의 참조가 해제됐을 수 있고, 요청 반환 시점에는 공통 요청 함수의 지역 입력·출력 Tensor 참조도 해제된다. Allocator 관측값과 순증감에는 당시 살아 있는 가중치, 입력, 활성값, KV Cache 등의 영향이 함께 반영되므로 모듈 독립 메모리 요구량 또는 메모리 누수로 해석할 수 없다.

### 진단 실행 전 검증 결과

| 검증 항목 | 결과 |
| --- | --- |
| VLM Python 파일 6개의 메모리 내 구문 검사 | PASS |
| 벤치마크·CLI·smoke_test의 `--help` | PASS |
| 0·음수 반복 횟수, 미정의 옵션의 조기 실패 | PASS (종료 코드 2) |
| 합성 forward 중첩 시간, 부모·자식 peak, 모듈 사이 및 마지막 구간 peak, 음수 순증감 | PASS |
| 합성 N=1·3·64의 호출 검증 및 불일치 횟수·입력 형태 거부 | PASS |
| 누락 구간·peak 초기화 실패 시 집계 미확인 처리 | PASS |
| 예외·인터럽트·부분 등록 실패 시 hook 제거, 미완료 구간 기록 | PASS |
| 합성 실행의 단일 로딩, Warm-up hook 비활성, 진단 경로 분리, 결과 저장 및 자원 수집 정리 | PASS |
| 기본 벤치마크의 요청 단위 단일 reset 및 진단 모드 기본 횟수 | PASS |
| 공통 생성 함수의 인자·Streamer 전달 및 합성 EOS/토큰 상한 종료 조건 | PASS |
| 변경 파일 공백 검사 (`git diff --check`) | PASS |

구문 검사는 `./.venv-vlm/bin/python -I -B -S`에서 `compile()`을 사용했다. `./.venv-vlm/bin/python -B src/vlm/benchmark.py --help`와 기존 `inference_cli.py`, `smoke_test.py`의 도움말, 벤치마크의 `--warmup 0`, `--runs -1`, `--runs 0`, 미정의 `--diagnose-phase-invalid` 인자를 검사했다. 합성 검사는 `./.venv-vlm/bin/python -I -B -S`의 표준 라이브러리 및 CPU 합성 객체로 수행했으며 실제 모델·CUDA Runtime·tegrastats를 실행하거나 새 결과 파일을 생성하지 않았다. 사전 검증 당시에는 실제 GPU 진단 실행과 수치 검증이 남아 있었으며, 후속 실행 결과를 아래에 기록한다.

추가 CUDA 동기화와 hook은 실행 흐름, 메모리 해제 시점 및 소요 시간에 영향을 줄 수 있다. 단일 고정 입력에 대한 진단 1회는 구간별 비교를 목적으로 하며 장시간 반복 안정성이나 성능 분포의 근거로 사용하지 않는다. 시스템 공유 RAM 여유 부족에 따른 OOM 가능성과 실제 계측 오버헤드는 미확인이다.

### 실제 단계별 진단 결과

실행 시작 시각은 `2026-12-18T06:51:36.881810+00:00`(UTC)이며, 프로젝트 루트에서 위 진단 재현 명령으로 Warm-up 1회와 진단 측정 1회를 수행했다. 원본 경로는 `results/vlm/benchmark/diagnostic-29fmxacb/`이다.

- [result.json](../../../results/vlm/benchmark/diagnostic-29fmxacb/result.json)
- [resource_samples.csv](../../../results/vlm/benchmark/diagnostic-29fmxacb/resource_samples.csv)
- [tegrastats.log](../../../results/vlm/benchmark/diagnostic-29fmxacb/tegrastats.log)
- [기존 05-E 원본 result.json](../../../results/vlm/benchmark/run-d_22rnmd/result.json)

기존 05-E와 모델 ID·리비전, 이미지 SHA-256, 질문, 추론 조건 및 의존성 버전이 모두 일치한다. 실제 GPU는 Orin, CUDA 빌드는 12.6, PyTorch는 2.8.0, Torchvision은 0.23.0, Transformers는 4.57.6이다. 전체 파라미터와 Buffer는 `cuda:0`, 파라미터는 BF16이며 Vision/Text SDPA 및 출력 장치 `cuda:0`를 확인했다.

| 항목 | Warm-up | 진단 |
| --- | ---: | ---: |
| JSON 요청 인덱스 | 1 | 2 |
| 이미지 토큰 / 전체 입력 토큰 | 234 / 266 | 234 / 266 |
| 생성 토큰 / Streamer 관측 토큰 | 64 / 64 | 64 / 64 |
| 마지막 토큰 ID | 13 | 13 |
| EOS 도달 | false | false |
| 토큰 상한 도달 | true | true |
| 종료 사유 | max_new_tokens | max_new_tokens |
| 상태 | PASS | PASS |

두 요청의 생성 토큰 ID 배열은 기존 05-E의 Warm-up 및 측정 3회 각각과 64개 전체가 순서까지 완전히 일치했다. EOS ID(151645, 151643)는 생성되지 않았다. 진단의 유효 측정은 1/1회이며 `phase_diagnostics.validation.status`는 PASS다. 응답 사실성 및 정량적 정확도 평가는 미수행 상태다.

### 실제 Forward 호출 횟수 및 입력 형태

| 단계 | 실제 호출 횟수 | 입력 | 입력 형태 | 입력 길이 |
| --- | ---: | --- | --- | ---: |
| Vision Encoder | 1 | hidden_states | [936, 1536] | 936 |
| 첫 Text Decoder | 1 | inputs_embeds | [1, 266, 2048] | 266 |
| 후속 Text Decoder | 63 | inputs_embeds | [1, 1, 2048] | 1 |
| 첫 전체 모델 | 1 | input_ids | [1, 266] | 266 |
| 후속 전체 모델 | 63 | input_ids | [1, 1] | 1 |
| Text Decoder 전체 | 64 | | | |
| 전체 모델 forward | 64 | | | |

Vision 입력 형태는 GPU 입력 `pixel_values`와 일치한다. `image_grid_thw=[1, 36, 26]`의 병합 전 패치는 936개이며 2×2 공간 병합 후 이미지 토큰은 234개다. 첫 전체 모델 호출은 이미지 입력을 받았고, 내부에서 Vision 호출이 종료된 뒤 DeepStack 특징을 받는 첫 Text Decoder가 실행됐다. 전체 모델 첫 호출이 종료된 뒤 첫 토큰을 CPU에서 관측했다. 이후 전체 모델 #2~64의 각 호출 안에 입력 길이 1인 Text Decoder 호출이 한 번씩 존재하고, 각 전체 모델 호출 종료 후 해당 신규 토큰을 관측했다. 후속 호출에는 이미지 및 DeepStack 특징 입력이 없었다.

원본의 64개 토큰 관측 시각, 모듈별 부모·자식 경계 및 입력 형태를 대조했으며 예상 횟수(model 64, vision 1, text 64)와 실제 횟수가 모두 일치했다. Warm-up에는 모듈 hook을 등록하지 않아 실제 모듈별 호출 횟수와 시간은 미계측이다.

### 실제 단계별 시간

모델 로딩은 50.950250초, Processor 로딩은 1.746250초, 중간 모델 검증을 포함한 전체 로딩은 52.715886초였다.

| 요청 지표 | Warm-up | 진단 |
| --- | ---: | ---: |
| 전처리 (s) | 0.975880 | 0.410456 |
| GPU 전송 (s) | 0.006076 | 0.007611 |
| TTFT (s) | 6.994527 | 0.951156 |
| Generate (s) | 12.943498 | 7.681234 |
| Decode (s) | 6.930514 | 7.150420 |
| 응답 처리 (s) | 0.099288 | 0.001883 |
| Generate 반환 후 처리 (s) | 0.099380 | 0.001955 |
| 전체 요청 (s) | 14.025247 | 8.104403 |
| Decode (tokens/s) | 9.0902 | 8.8107 |

모듈별 진단 시간은 CUDA 동기화 이후 기록한 시작·종료 시각의 차이다. 후속 호출 통계의 표본은 각 모듈의 63개 forward이며, Vision과 첫 forward의 단일 표본은 합계·평균·최솟값·최댓값이 동일하다.

| 단계 | 횟수 | 합계 (s) | 평균 (s) | 최소 (s) | 최대 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vision | 1 | 0.292012 | 0.292012 | 0.292012 | 0.292012 |
| 첫 Text Decoder | 1 | 0.200015 | 0.200015 | 0.200015 | 0.200015 |
| 첫 전체 모델 | 1 | 0.515987 | 0.515987 | 0.515987 | 0.515987 |
| 후속 Text Decoder | 63 | 5.986066 | 0.095017 | 0.093417 | 0.105082 |
| 후속 전체 모델 | 63 | 6.877373 | 0.109165 | 0.106414 | 0.118828 |
| Text Decoder 전체 | 64 | 6.186081 | 0.096658 | 0.093417 | 0.200015 |
| 전체 모델 forward | 64 | 7.393360 | 0.115521 | 0.106414 | 0.515987 |

생성 시작부터 Streamer 첫 토큰 관측까지는 0.529870초였다. 이 구간은 첫 전체 모델 forward(0.515987초)를 포함하고, 첫 전체 모델은 Vision(0.292012초)과 첫 Text Decoder(0.200015초)를 포함한다. 후속 전체 모델 forward 합계(6.877373초)는 후속 Text Decoder 합계(5.986066초)를 포함한다. 상위 시간에는 하위 hook의 동기화·통계 조회·초기화 비용도 포함되며 모듈 외부의 생성 준비, 토큰 선택 및 CPU 전달 등이 별도 시간으로 존재한다. 중첩된 시간은 중복 합산하지 않는다.

### 실제 CUDA 메모리 및 peak 검증

원본의 byte 값을 MiB(2²⁰ bytes) 단위로 변환했다. 순증감은 종료값에서 시작값을 뺀 값이다.

| 구간 | Allocated 시작 | 종료 | peak | 순증감 | Reserved 시작 | 종료 | peak | 순증감 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 로딩 | 0.00 | 4059.46 | 4059.46 | +4059.46 | 0.00 | 4086.00 | 4086.00 | +4086.00 |
| Warm-up | 4059.46 | 4068.59 | 4122.26 | +9.13 | 4086.00 | 4166.00 | 4166.00 | +80.00 |
| 진단 | 4068.59 | 4068.59 | 4122.26 | 0.00 | 4166.00 | 4166.00 | 4166.00 | 0.00 |

로딩의 `load_begin`과 `load_start`에서 Allocated/Reserved는 0이며, `model_loaded`, `load_end`, `load_return`에서 4059.46/4086.00 MiB였다. 진단의 모든 경계에서 Reserved는 4166.00 MiB이고 모든 구간의 Reserved peak와 순증감은 각각 4166.00 MiB, 0이다. 주요 Allocated 경계 및 구간별 집계는 아래와 같다. 경계 번호는 원본 `phase_diagnostics.boundaries`의 인덱스다.

| 구간 | 경계 | Allocated 시작 | 종료 | peak | 순증감 |
| --- | --- | ---: | ---: | ---: | ---: |
| 전처리 | 1→2 | 4068.59 | 4068.59 | 4068.59 | 0.00 |
| GPU 전송 | 2→3 | 4068.59 | 4071.33 | 4071.33 | +2.75 |
| 생성 시작~첫 토큰 관측 직후 | 4→11 | 4071.33 | 4101.31 | 4122.26 | +29.98 |
| 첫 전체 모델 | 5→10 | 4071.34 | 4100.72 | 4122.26 | +29.38 |
| Vision | 6→7 | 4072.60 | 4076.25 | 4110.77 | +3.66 |
| 첫 Text Decoder | 8→9 | 4076.50 | 4106.64 | 4122.26 | +30.13 |
| 첫 토큰 관측 직후~생성 종료 | 11→264 | 4101.31 | 4071.34 | 4108.78 | -29.97 |
| 응답 처리 | 264→265 | 4071.34 | 4071.34 | 4071.34 | 0.00 |
| 요청 반환 | 265→266 | 4071.34 | 4068.59 | 4071.34 | -2.75 |

| 후속 Decode 모듈 | 횟수 | Allocated 시작값 범위 (MiB) | 종료값 범위 (MiB) | 최대 Allocated peak (MiB) | 호출당 순증감 (KiB) | 호출별 순증감 합계 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 전체 모델 | 63 | 4101.02~4107.80 | 4101.41~4108.20 | 4108.57 | +409 | +25.16 |
| Text Decoder | 63 | 4101.02~4107.80 | 4101.13~4107.92 | 4108.57 | +116 | +7.14 |

호출별 순증감은 각 forward 내부 경계의 차이이며 호출 사이의 메모리 해제도 발생한다. 부모·자식 순증감과 peak는 중복 합산하지 않는다. 연속된 첫 토큰 관측 직후~생성 종료 구간에는 호출 사이의 처리와 생성 종료 시 메모리 해제도 포함된다.

**진단의 최대 Allocated 4122.26 MiB는 계측 범위에서 첫 Text Decoder forward 중 발생했다.** 당시 살아 있던 모델 가중치, 이미지·텍스트 입력, 활성값, KV Cache 등 전체 CUDA Allocator의 현재 사용량을 포함하는 절대 peak다. 해당 모듈만의 독립 메모리 요구량은 이 통계로 산출할 수 없다. 진단 요청 반환 시 Allocated와 Reserved는 모두 요청 시작값으로 복귀했다.

| 검증 항목 | 로딩 | Warm-up | 진단 |
| --- | ---: | ---: | ---: |
| 기록 경계 수 | 5 | 2 | 267 |
| 비중첩 구간 수 | 4 | 1 | 266 |
| 검증된 peak 구간 수 | 4 | 1 | 266 |
| 불완전 구간 / null peak | 0 / 0 | 0 / 0 | 0 / 0 |
| 전체 peak 집계 검증 | PASS | PASS | PASS |

원본의 총 271개 구간에서 경계 인덱스 연속성, 시간 순서, 현재값과 peak의 관계, 순증감을 재검산했다. 상위 memory span 및 모든 forward의 peak는 포함된 비중첩 구간 peak의 최댓값과 일치하며 전체 요청 peak는 `cuda_after.max_*`와 일치한다. `unclosed_segment_start_boundary`는 모두 `null`이며 `open_calls`는 빈 배열이다. JSON의 `null`은 미종료 구간 표시와 최상위 모델 호출의 부모 필드에만 존재한다.

### 시스템 자원 및 정리 상태

| 구간 | 메모리 표본 수 | MemAvailable 표본 최소 (MiB) | Swap 표본 최대 (MiB) | 유효 GPU 표본 수 | GR3D_FREQ 평균 (%) | 표본 최대 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 로딩 | 251 | 1044.98 | 1156.25 | 252 | 4.52 | 26 |
| Warm-up | 69 | 563.70 | 1329.00 | 68 | 36.35 | 99 |
| 진단 | 40 | 568.52 | 1328.75 | 39 | 60.77 | 91 |

전체 메모리 표본은 417개, tegrastats 표본은 431개이며 GPU 사용률 파싱 실패는 0개다. 요청한 수집 주기는 200ms이고 전체 수신 간격 평균은 메모리 214.85ms, GPU 200.46ms였다. 최대 수신 간격은 각각 3124.69ms, 736.42ms로 표본 사이의 순간 변화는 미확인이다.

| 검증 항목 | 결과 |
| --- | --- |
| 전체 실행, 로딩 및 각 요청 상태 | PASS |
| 생성 수, 종료 사유, 05-E 생성 토큰 ID 배열 비교 | 일치 |
| 실제 모듈 호출 순서, 시간 및 입력 형태 | PASS |
| 전체 peak 집계 및 구간 연속성 | PASS |
| 요청 반환 및 열린 호출·구간 | `request_returned=true`, 열린 호출·미종료 구간 없음 |
| 원본 CSV·tegrastats 표본 수 및 구간 집계 | 일치 |
| 계측 및 자원 수집 오류 | `errors=[]`, `resource_collection.errors={}` |

기존 계측 소스의 `ExitStack`은 등록된 pre/post hook 6개의 제거를 처리한다. `ResourceMonitor.stop()`은 tegrastats 자식 프로세스 종료·회수 및 수집 스레드 join을 처리하며 벤치마크는 이후 결과를 저장한다. 요청 정상 반환, 닫힌 호출 및 오류가 없는 결과는 정상 정리 경로와 부합한다. 실제 hook 잔존 개수, 자식 프로세스의 최종 종료 코드와 종료 신호는 기록되지 않아 직접 확인할 수 없다. 결과 검토 및 문서 반영 과정에서는 저장된 원본과 계측 소스만 읽기 전용으로 대조했으며 추가 GPU 추론은 수행하지 않았다.

### 결과 분석 및 완료 판단

후속 Decode 관측 시간 7.150420초는 진단 전체 생성 시간(7.681234초)의 약 93.09%, 전체 요청 시간(8.104403초)의 약 88.23%를 차지했다. 후속 전체 모델 forward 합계는 생성 시간의 약 89.53%, 후속 Text Decoder 합계는 약 77.93%다. 각 비율은 포함 관계가 있어 합산하지 않는다. 이 고정 조건에서 시간의 주요 지배 구간은 후속 Decode이며 연산, 메모리 대역폭, KV Cache 접근 등 내부 하드웨어 병목 원인은 미확인이다.

| 지표 | 05-E 기준 성능 (측정 3회 평균) | 05-F 단계별 진단 (1회) |
| --- | ---: | ---: |
| TTFT (s) | 0.4512 | 0.9512 |
| Generate (s) | 7.0064 | 7.6812 |
| Decode (s) | 6.5979 | 7.1504 |
| 전체 요청 (s) | 7.0506 | 8.1044 |
| Decode (tokens/s) | 9.5486 | 8.8107 |

05-E의 기존 기준 성능과 원본 결과를 유지한다. 05-F는 hook, CUDA 동기화 및 경계별 peak 초기화까지 포함한 별도 계측값이다. 두 실행의 시간 차이에는 계측 방식, 실행별 변동 및 시스템 자원 상태가 함께 영향을 줄 수 있어 계측 오버헤드의 크기는 확정할 수 없다.

| 기존 목표 | 실제 확인 결과 | 판정 |
| --- | --- | --- |
| 이미지 처리 비용 | CPU 전처리, GPU 전송, Vision forward의 시간 및 CUDA 구간 메모리 확인 | 충족 |
| Prefill 비용 | 첫 전체 모델 및 첫 Text Decoder 호출의 입력 길이, 시간, peak 및 순증감 확인 | 충족 |
| Decode 비용 | 후속 63회 전체 모델·Text Decoder의 호출 시간 통계, 모듈별 peak 및 생성 종료까지의 메모리 변화 확인 | 충족 |
| 단계별 비교의 유효성 | 호출 순서, 생성 토큰 ID 일치, 비중첩 peak 집계 및 정상 정리와 부합하는 기록 확인 | 충족 |

기존 목표인 이미지 처리, Prefill, Decode 구간의 시간 및 CUDA 메모리 비교를 모듈 단위로 달성했다. 05-A~E의 완료 기록과 함께 Lab 05-F 및 전체 Lab 05를 완료 상태로 갱신한다. Vision 내부 세부 연산과 하드웨어 병목 원인 분석은 아래 미확인 항목으로 남긴다.

### 목표 대비 미확인 항목

| 분석 대상 | 남은 확인 사항 |
| --- | --- |
| 이미지 처리 및 Prefill | Vision 내부 Patch Merger·DeepStack, Text Decoder 내부 개별 연산의 독립 시간 및 메모리 비용 |
| Decode | GPU 연산·메모리 대역폭, SDPA 내부 GPU 커널, 토큰별 CPU 복사 및 동기화 비용, KV Cache 자체의 단계별 메모리 변화 |
| 공유 RAM 및 Swap | 실제 Swap I/O 및 지연 시간 영향, 장시간 반복 또는 긴 문맥에서의 메모리 여유 |
| 계측 | Streamer·자원 수집·hook·추가 동기화·peak 초기화 각각의 오버헤드 및 미계측 성능과의 차이 |
| 자원 정리 | 실제 hook 잔존 개수 및 tegrastats 자식 프로세스 최종 종료 코드·종료 신호 |
| 일반화 및 품질 | 다른 입력 및 생성 길이의 성능, 반복 실행 안정성, 정량적 답변 정확도 |

진단은 단일 고정 입력의 1회 측정이며, 공유 RAM 여유 감소에 따른 OOM, Swap I/O의 지연 영향, 표본 사이 순간 피크 누락, 토큰 상한에 따른 응답 잘림 및 계측에 따른 실행 흐름·메모리 해제 시점 변화는 잠재적 위험으로 남는다. 장시간 안정성이나 성능 분포, 최적화 효과는 추가 실험으로 확인할 대상이다.

## 후속 실험 계획

Lab 06은 Planned 상태이며 이번 고정 조건에서 큰 비중을 차지한 후속 Decode 비용과 제한적인 공유 RAM 여유를 우선 검토 대상으로 삼는다. KV Cache 및 생성 경로, 정밀도 변경·양자화의 적용 가능성과 지연 시간·메모리·응답 품질의 변화를 비교할 계획이다. Vision Token Compression도 이미지 처리와 Prefill 비용 및 답변 품질을 비교할 후보로 유지한다. 적용할 최적화 방법과 실제 효과는 실험을 통해 확인할 대상이다.

[이전 Lab 04 · YOLO26n](../lab-04-yolo26n/README.md) · [Lab 목차](../README.md) · [다음 Lab 06 · VLM 최적화](../lab-06-vlm-optimization/README.md)
