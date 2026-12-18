# Lab 05. On-Device VLM Deployment

**상태 · Planned (환경 구성 파일 작성)**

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
- 기존 Lab 04 환경은 Python 3.10.12, aarch64, JetPack 6.2.1, CUDA 12.6 기반이다. PyTorch 2.8.0, Torchvision 0.23.0과 NumPy 1.26.4를 유지하며 시스템 site-packages를 참조하지 않는 별도 `.venv-vlm`을 구성한다.
- [주요 의존성 버전 제약](../../../requirements/vlm-jetson.txt)은 PyTorch, NumPy, Transformers 4.57.6, Accelerate 1.11.0 등 Python 3.10 및 PyTorch 2.8.0의 메타데이터 요구 조건을 충족하는 후보 버전을 고정한다. 전체 전이 의존성의 버전 및 해시를 고정하는 Lockfile은 설치 결과를 기반으로 별도 작성할 수 있다. [Transformers 의존성 명세](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/dependency_versions_table.py) · [Accelerate 의존성 명세](https://github.com/huggingface/accelerate/blob/v1.11.0/setup.py)
- [환경 구성 스크립트](../../../scripts/setup_vlm_env.sh)는 기존 `.cache/virtualenv.pyz`를 이용하고, PyTorch·Torchvision·NumPy의 기존 캐시 휠을 SHA-256 및 내부 메타데이터 검증 후 `.cache/vlm/wheels/`에 복사한다. 일반 의존성은 PyPI의 바이너리 휠을 사용하며 설치용 캐시와 임시 파일은 `.cache/vlm/`에 저장한다. 캐시 파일이 누락되거나 해시가 다르면 중단한다.
- 실제 환경 생성은 아직 수행하지 않았다. 이후 다운로드 승인을 받은 후 프로젝트 루트에서 `./scripts/setup_vlm_env.sh`를 실행해 `pip check`, 패키지 버전·설치 위치 및 로컬 휠 출처를 검사한다. 중간 실패 시 부분적으로 생성된 환경은 보존되며 재실행은 중단된다.

Lab 05-A의 `free -h` 조회에서 전체 7.4 GiB, 가용 4.3~4.4 GiB의 공유 RAM을 확인했다. 모델 가중치 약 3.97 GiB에 Vision Encoder의 중간 활성값, KV Cache 및 CUDA Runtime용 메모리가 추가로 필요하므로 현재 RAM에서 16bit 추론은 미검증이며 OOM 가능성이 높다.

최초 실행은 이미지 1장, Vision Token 64~256개 목표(전처리 후 실제 토큰 수 검사), 최대 생성 64토큰, BF16 및 PyTorch SDPA로 계획한다. 모델과 입력 Tensor의 CUDA 배치, CPU offload 여부, 실제 GPU 실행을 검증한다. FlashAttention, bitsandbytes, vLLM은 최초 환경 구성에서 제외한다.

## 후속 실험 계획

예상 파이프라인은 이미지 전처리 → Vision Encoder → LLM 입력 결합 → Prefill → Decode다. 기준선에는 모델·Runtime 버전, 이미지 크기와 해상도 처리 방식, 질문·출력 토큰 수, Warm-up과 반복 횟수를 기록할 계획이다. TTFT는 요청 시작부터 첫 출력 토큰까지로 정의하고, 지속 생성 속도는 Decode 구간을 기준으로 측정한다. Jetson의 공유 RAM과 GPU 사용률은 실행 시간과 대응되도록 수집할 계획이다.

[이전 Lab 04 · YOLO26n](../lab-04-yolo26n/README.md) · [Lab 목차](../README.md) · [다음 Lab 06 · VLM 최적화](../lab-06-vlm-optimization/README.md)
