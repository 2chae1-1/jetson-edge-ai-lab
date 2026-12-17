# Jetson Edge AI Engineering Lab

NVIDIA Jetson Orin Nano Super에서 온디바이스 AI 모델을 실행·배포하고, 최적화가 지연 시간과 하드웨어 자원 사용에 미치는 영향을 분석한다. 네이티브 CUDA부터 Docker GPU 연동, PyTorch 객체 탐지, Vision-Language Model(VLM)로 실험을 확장한다. 각 Lab 문서에서 코드, 재현 명령, 실측 결과와 해석을 확인할 수 있다.

## 기준 실험 환경

| 구성 요소 | 버전 및 구성 |
| --- | --- |
| 하드웨어 | NVIDIA Jetson Orin Nano Super 8GB |
| OS / 아키텍처 | Ubuntu 22.04.5 LTS / ARM64 |
| JetPack / L4T | 6.2.1 / 36.4.4 |
| CUDA Toolkit / TensorRT / cuDNN | 12.6.68 / 10.3.0 / 9.x |
| Python / PyTorch / Torchvision | 3.10.12 / 2.8.0 / 0.23.0 |
| Ultralytics | 8.4.244 (`ultralytics-opencv-headless`) |

## Lab 로드맵

| Lab | 주제 | 주요 기술 | 상태 | 문서 |
| --- | --- | --- | --- | --- |
| 01 | Jetson Environment Analysis | JetPack, Linux, CUDA, 시스템 자원 | Completed | [환경 분석](docs/labs/lab-01-jetson-environment.md) |
| 02 | Native CUDA Programming | CUDA Kernel, GPU Memory, Vector Addition | Completed | [네이티브 CUDA](docs/cuda_basics.md) |
| 03 | Docker GPU Integration | Docker, NVIDIA Container Runtime | Completed | [Docker GPU 연동](docs/docker_basics.md) |
| 04 | PyTorch & YOLO26n Engineering | PyTorch, CUDA, Benchmark, FP32/TF32 | Completed | [YOLO26n 통합 문서](docs/labs/lab-04-yolo26n/README.md) |
| 05 | On-Device VLM Deployment | VLM, Vision Encoder, LLM Inference | Planned | [VLM 배포 계획](docs/labs/lab-05-vlm-deployment/README.md) |
| 06 | VLM Optimization | Quantization, Token Compression, KV Cache, TensorRT | Planned | [VLM 최적화 계획](docs/labs/lab-06-vlm-optimization/README.md) |

실험별 시작점과 코드 링크는 [Lab 문서 목차](docs/labs/README.md)에서 확인할 수 있다.

## Lab 04 주요 성과

| 영역 | 확인한 결과 |
| --- | --- |
| 환경 구성 | Jetson 호환 PyTorch 설치, NumPy ABI 및 Python 의존성 문제 해결 |
| GPU 검증 | Orin에서 CUDA 행렬 곱셈과 YOLO26n 추론 성공 |
| 객체 탐지 | CPU와 GPU에서 각각 Person 4개·Bus 1개 탐지, JSON과 시각화 이미지 저장 |
| 반복 측정 | 조건별 추가 Warm-up 10회와 측정 100회, Intra-op 5 / Inter-op 6 |
| Precision Policy | IEEE FP32와 cuDNN Convolution TF32 허용 정책을 Getter로 검증 |
| 수치 비교 | 동일 GPU 모델과 입력으로 Raw Output 1,422,400개 원소의 오차 계산 |

## 핵심 벤치마크 결과

YOLO26n, Batch Size 1, 실제 입력 640 × 640, FP32 Tensor 조건에서 메모리 이미지의 `predict()` 호출을 측정했다.

| 실험 | Mean Wall-clock | P95 | CV |
| --- | ---: | ---: | ---: |
| CPU IEEE FP32 | 752.857 ms | 970.536 ms | 20.75% |
| GPU IEEE FP32 | 37.081 ms | 38.218 ms | 1.63% |
| GPU cuDNN TF32 허용 | 39.214 ms | 43.161 ms | 3.34% |

IEEE FP32에서 GPU Speedup은 약 **20.30×**였다. 이번 실행에서 cuDNN Conv TF32 허용 조건의 평균 지연 시간은 GPU IEEE FP32보다 **5.75%** 높았다. 실제 TF32 Kernel 사용 여부는 미확인이다. 측정 경계, 단계별 시간, 출력 오차 및 자원 관측 범위는 [Lab 04-C 실험 문서](docs/yolo_benchmark.md)에 기록했다.

## 저장소 구성

| 경로 | 용도 |
| --- | --- |
| [docs/](docs/), [docs/labs/](docs/labs/) | 실험 문서와 Lab 목차 |
| [src/cuda/](src/cuda/), [src/yolo/](src/yolo/) | CUDA Vector Addition, YOLO 추론·반복 측정·수치 비교 |
| [scripts/](scripts/), [requirements/](requirements/) | Docker·Python 환경 재현 스크립트와 주요 의존성 |
| `models/`, `.cache/`, `build/` | 로컬 모델, 입력·실험 결과, 컴파일 산출물. Git 제외 |
| `runs/` | 이전 CLI Smoke Test의 로컬 출력 |

프로젝트 외부 저장, 대용량 다운로드 및 시스템 변경은 [개발 규칙](AGENTS.md)을 따른다.

## 다음 실험

[Lab 05](docs/labs/lab-05-vlm-deployment/README.md)에서 8GB Jetson에 적합한 VLM을 선정하고 이미지 질의응답의 기준 성능과 병목을 확인할 계획이다. [Lab 06](docs/labs/lab-06-vlm-optimization/README.md)에서는 해당 기준선을 바탕으로 정밀도, 메모리 및 실행 경로 최적화를 비교할 계획이다.
