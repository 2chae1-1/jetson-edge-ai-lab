# Lab 05. On-Device VLM Deployment

**상태 · In Progress (05-A 환경·CUDA 검증 완료, 05-B 코드 작성)**

Jetson Orin Nano Super 8GB에서 이미지와 자연어 질문을 입력받아 답변을 생성하는 VLM을 로컬에 배포할 계획이다. 모델 후보는 Vision Encoder와 LLM의 크기, 이미지당 Vision Token 수, 컨텍스트 길이에 따른 메모리 요구량, ARM64·CUDA Runtime 지원 여부를 기준으로 검토한다.

| Sub Lab | 주제 | 실험 계획 |
| --- | --- | --- |
| 05-A | Model Selection | 경량 VLM 후보 선정 및 격리 환경 설계 |
| 05-B | Initial Deployment | 로컬 가중치 로드, 실제 모델·Tensor 장치 및 첫 응답 확인 |
| 05-C | Inference Pipeline | 이미지 전처리, 질문 토큰화, Vision Token 결합, 답변 생성까지 구현 |
| 05-D | Model Architecture | Vision Encoder, 연결 모듈, LLM의 입력과 출력 및 메모리 역할 분석 |
| 05-E | Performance Benchmark | TTFT(Time to First Token), 생성 Tokens/sec, RAM, GPU 사용률 측정 |
| 05-F | Bottleneck Analysis | 이미지 처리, Prefill, Decode 구간의 시간 및 메모리 비교 |

## Lab 05-A. 모델 후보 및 환경 설계

- 우선 후보는 `Qwen/Qwen3-VL-2B-Instruct`로 선정했다. 공식 저장소의 16bit Safetensors 가중치는 약 4.26 GB이며, Transformers에서 Qwen3-VL 모델 클래스를 지원한다. 모델 다운로드, 로드 및 추론 성공은 아직 확인하지 않았다. [공식 모델 카드](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [파일 목록](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/main)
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

소규모 CUDA 행렬 곱셈의 정상 실행을 확인한 결과이며 전체 VLM 추론의 메모리 요구량과 모델별 연산 호환성은 후속 실험에서 검증한다.

Lab 05-A의 `free -h` 조회에서 전체 7.4 GiB, 가용 4.3~4.4 GiB의 공유 RAM을 확인했다. 모델 가중치 약 3.97 GiB에 Vision Encoder의 중간 활성값, KV Cache 및 CUDA Runtime용 메모리가 추가로 필요하므로 현재 RAM에서 16bit 추론은 미검증이며 OOM 가능성이 높다.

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

프로젝트 루트에서 사용자가 명시적으로 아래 명령을 실행할 때 다운로드한다.

```bash
./.venv-vlm/bin/python -B src/vlm/download_model.py --download
```

### 최초 추론 구현

[기능 검증 스크립트](../../../src/vlm/smoke_test.py)는 다운로드한 고정 리비전의 로컬 스냅샷과 기존 `.cache/samples/bus.jpg` (810×1080)를 사용한다. 실행 전에 필수 모델 파일의 존재 및 크기를 검사하고, 오프라인 설정과 `local_files_only=True`를 적용한다.

| 실행 조건 | 설정 |
| --- | --- |
| 모델 및 장치 | 전체 모델 BF16, `device_map={"": "cuda:0"}` |
| Attention | PyTorch SDPA |
| 배치 | 1 (이미지 1장) |
| 이미지 토큰 | 최대 256개, 전처리 결과 검사 |
| 생성 | 최대 64개 신규 토큰, greedy decoding (`do_sample=False`, `num_beams=1`) |
| 질문 | 이 이미지에 어떤 내용이 보이는지 한국어로 간단히 설명해 주세요. |
| CPU/Disk offload | 사용 안 함 |

모델의 Vision Patch 크기(16)와 Spatial Merge 크기(2)를 기반으로 토큰당 픽셀 수를 계산하고 전처리의 최대 픽셀 수를 `256 × (16 × 2)² = 262,144`로 제한한다. 이미지 토큰은 `input_ids`에 포함된 이미지 placeholder 개수로 집계하고 `image_grid_thw` 및 Merge 크기를 이용한 계산값과 대조한다. 생성 전에 256개 초과 여부를 검사한다. [고정 리비전 모델 설정](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json)

```bash
./.venv-vlm/bin/python -B src/vlm/smoke_test.py
```

스크립트는 모델 로딩, 전처리, 생성 단계를 출력하고 모델 파라미터의 실제 장치·dtype, Buffer 장치, Device Map, Attention 구현, CUDA 입력 및 출력 장치를 검사한다. 이미지 토큰 수, 입력·생성 토큰 수(EOS 포함), 응답, 실행 명령, 라이브러리 버전 및 실행 조건을 `results/vlm/smoke_test/run-*/result.json`에 기록한다. CUDA 최대 Allocated/Reserved는 모델 로딩 직전부터 생성 종료까지의 PyTorch CUDA Allocator 기준 byte 단위로 저장하며 Jetson의 시스템 전체 공유 RAM 사용량과는 측정 범위가 다르다. OOM 등 Python 예외 발생 시 실패 단계와 오류를 기록하고 종료한다. 정밀도 변경 및 offload를 이용한 자동 재시도는 수행하지 않는다.

### 검증 상태 및 한계

| 항목 | 상태 |
| --- | --- |
| 고정 SHA, 파일 목록 및 크기 조회 | 완료 |
| 다운로드 및 최초 추론 코드 작성 | 완료 |
| Python 3.10 구문·컴파일 정적 검사, 공식 메타데이터와 코드·문서 대조 | PASS |
| 파일 다운로드 및 해시 검사 실행 | 미검증 |
| 전체 BF16 모델 CUDA 로딩 및 메모리 적합성 | 미검증 |
| 실제 이미지 토큰 수, 응답 및 CUDA 메모리 기록 | 미검증 |

이번 실행 계획은 단일 이미지 기능 검증이다. 8GB 공유 RAM에서 모델 로딩 또는 생성 도중 CUDA OOM이나 시스템 메모리 부족이 발생할 수 있다. 시스템 OOM으로 프로세스가 강제 종료될 경우 JSON 결과를 기록하지 못할 수 있다. 저장 공간, 원격 서버 연결 및 모델별 SDPA 실행 호환성도 실제 실행 시 확인해야 한다.

## 후속 실험 계획

예상 파이프라인은 이미지 전처리 → Vision Encoder → LLM 입력 결합 → Prefill → Decode다. 기준선에는 모델·Runtime 버전, 이미지 크기와 해상도 처리 방식, 질문·출력 토큰 수, Warm-up과 반복 횟수를 기록할 계획이다. TTFT는 요청 시작부터 첫 출력 토큰까지로 정의하고, 지속 생성 속도는 Decode 구간을 기준으로 측정한다. Jetson의 공유 RAM과 GPU 사용률은 실행 시간과 대응되도록 수집할 계획이다.

[이전 Lab 04 · YOLO26n](../lab-04-yolo26n/README.md) · [Lab 목차](../README.md) · [다음 Lab 06 · VLM 최적화](../lab-06-vlm-optimization/README.md)
