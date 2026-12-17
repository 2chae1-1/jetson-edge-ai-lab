# Jetson Edge AI Engineering Lab

NVIDIA Jetson에서 GPU 가속, AI 모델 배포와 추론 최적화를 학습하고 실험하는 기술 저장소다. 실험마다 목적과 조건을 정의하고, 실제 실행 결과와 분석을 재현 가능한 코드 및 기술 문서로 축적한다. 완성형 AI 애플리케이션 개발은 이 저장소의 목표에 포함하지 않는다.

## 핵심 목적

- NVIDIA Jetson 개발 생태계와 구성 요소 이해
- CUDA 및 GPU 가속 원리 학습
- AI 모델 배포 및 추론 엔진 실습
- 모델 경량화 및 추론 최적화 실험
- 하드웨어 자원 사용량 및 성능 비교
- 재현 가능한 실험 코드와 기술 문서 축적

## 기준 실험 환경

기존 프로젝트에 기록된 기준 환경이다. 개별 실험의 실제 확인 항목과 실행 조건은 각 기술 문서를 참고한다.

| 구성 요소 | 기준 |
| --- | --- |
| 하드웨어 | NVIDIA Jetson Orin Nano Super 8GB |
| OS | Ubuntu 22.04.5 LTS (ARM64) |
| JetPack | 6.2.1 (L4T 36.4.4) |
| CUDA | 12.6 |
| TensorRT | 10.3.0 |
| Python | 3.10.12 |
| 프로젝트 시작 시 가용 저장 공간 | 34 GB |

## 완료된 실험

아래 결과는 사용자가 일반 SSH 터미널에서 확인한 기록이다.

| 실험 | 확인된 결과 | 문서 및 코드 |
| --- | --- | --- |
| Step 3: 네이티브 CUDA GPU 연산 | CUDA 런타임 12.6 (12060), Orin GPU, 컴퓨트 기능 8.7 확인. 벡터 덧셈 1,025개 결과가 CPU 계산과 모두 일치 | [CUDA 실험 문서](docs/cuda_basics.md), [CUDA 소스](src/cuda/vector_add.cu) |
| Step 4: Docker 기반 CUDA GPU 연동 | Docker 28.2.2, NVIDIA Container Runtime 등록 확인. `nvcr.io/nvidia/l4t-cuda:12.6.11-runtime` 이미지(2.09GB)에서 같은 GPU·런타임과 1,025개 결과 일치 확인. 실행 후 남은 컨테이너 없음 | [Docker 실험 문서](docs/docker_basics.md), [실행 스크립트](scripts/run_cuda_docker.sh) |
| Lab 04-A: PyTorch 및 YOLO26n 추론 환경 구성 | PyTorch 2.8.0, Torchvision 0.23.0, CUDA 12.6, CUDA Available=True, Orin 확인. NumPy → PyTorch → CUDA 행렬 곱셈 → NumPy 변환 PASS, pip check 통과, YOLO26n 모델 다운로드 성공 | [환경 구성 문서](docs/pytorch_yolo_setup.md), [재현 스크립트](scripts/setup_yolo_env.sh), [주요 의존성 명세](requirements/yolo-jetson.txt) |
| Lab 04-B: Python 단일 이미지 객체 탐지 | 구현·GPU/CPU 실행 검증 완료. YOLO26n FP32, 실제 장치 `cuda:0` / `cpu`, 양쪽 모두 Person 4개·Bus 1개 탐지 및 이미지·JSON 저장 성공. 추론 28.379 / 339.445 ms, 단일 실행 Inference Speedup 약 11.96배. 장치 기록 수정 및 `half` Deprecated 경고 해소 확인 | [추론 실험 문서](docs/yolo_inference.md), [Python 코드](src/yolo/inference.py) |

Docker의 수동 GPU 실행은 `sudo docker run`으로 성공했다. 일반 사용자 `linux`는 `docker` 그룹에 속하지 않아 소켓 접근 권한 오류가 발생했다. 실행 스크립트는 기본적으로 일반 사용자 권한을 사용하며, 사용자가 `--sudo`를 명시한 경우에만 Docker 명령에 sudo를 적용한다. 변경된 스크립트 자체의 실제 GPU 실행은 아직 확인하지 않았다.

Lab 04-A 환경 구성과 Lab 04-B Python 단일 이미지 추론의 구현·실행 검증을 완료했다. GPU·CPU 결과 JSON으로 동일 입력·설정과 탐지 결과를 대조했다. 단계별 합산 기준 Speedup은 약 4.70배이며, 합산 시간은 실제 End-to-End Latency가 아니다. GPU/CPU Inference-only FPS 약 35.24 / 2.95는 단일 측정값의 환산 수치로 실제 영상 처리 FPS가 아니다. 자세한 측정 조건, 반올림 기준과 수치 차이는 [Lab 04-B 문서](docs/yolo_inference.md)에 기록했다.

Lab 04-C의 [CPU/GPU 반복 벤치마크 코드](src/yolo/benchmark.py) 구현과 비추론 검사를 완료했다. 최초 실행 시간과 추가 Warm-up을 분리하고, 메모리에 로딩한 단일 이미지의 단계별 시간·predict Wall-clock 및 통계를 CSV/JSON으로 저장한다. **실제 CPU/GPU 반복 추론과 성능 측정은 미검증**이며 일반 SSH 터미널에서 사용자가 수행한다. 실행 방법과 측정 범위는 [Lab 04-C 문서](docs/yolo_benchmark.md)를 참고한다. 자원 모니터링은 아직 구현하지 않았다. Lab 04-A의 새 환경 재현 스크립트도 실제 설치 실행은 미검증이며, 기존 `.venv`가 있으면 변경 없이 중단하도록 작성했다. 샌드박스의 GPU 접근 실패와 일반 SSH 터미널의 성공 기록은 CUDA 실험 문서에 구분해 기록되어 있다.

## 예정된 실험

다음 항목은 실험 계획이며 구현 완료나 성능 검증을 의미하지 않는다.

- [ ] Lab 04-C: 구현된 CPU/GPU 반복 벤치마크의 실제 측정 검증 (메모리 이미지 predict Wall-clock, 전체 영상 파이프라인 제외)
- [ ] TensorRT 추론 엔진 변환 및 동일 조건에서 지연 시간·처리량 비교
- [ ] 모델 경량화 및 정밀도 변경에 따른 정확도·자원 사용량 비교
- [ ] CPU·GPU·메모리 등 하드웨어 자원 사용량과 성능 측정
- [ ] 경량 비전 언어 모델의 Jetson 로컬 추론 실험
- [ ] 웹캠 입력을 이용한 추론 파이프라인의 전체 지연 시간 측정

## 저장소 구성

기존 디렉터리 구성을 유지하며 각 경로를 다음 실험 용도로 사용한다. 경로가 있다고 해서 관련 기능이 구현된 것은 아니다.

| 경로 | 용도 |
| --- | --- |
| `configs/`, `docker/`, `scripts/` | 실험 설정, 실행 환경, 재현용 실행 스크립트 |
| `src/cuda/`, `src/yolo/`, `src/detection/`, `src/tensorrt/` | CUDA, YOLO 객체 탐지, TensorRT 실험 코드 |
| `src/vlm/`, `src/web/` | 비전 언어 모델 실험과 결과 확인용 인터페이스 코드 |
| `models/`, `data/`, `logs/`, `results/` | 로컬 모델, 입력 데이터, 로그, 실험 결과 |
| `benchmarks/`, `tests/`, `docs/` | 성능 측정, 검증, 기술 문서 |

## 실험 기록 및 작업 규칙

기술 문서는 실험 목적, 배경 지식, 실험 환경, 구현 방법, 실제 결과, 결과 분석, 트러블슈팅, 한계 및 참고 자료를 중심으로 작성한다. 명령어와 의존성, 입력 및 측정 조건을 기록하고, 확인한 사실과 해석·미확인 항목을 구분한다. 성능 비교는 같은 조건에서 실제 측정한 결과를 근거로 한다.

작업 시 [개발 규칙](AGENTS.md)을 따른다. 모델·데이터·캐시·결과는 가능한 한 프로젝트 내부에 보관하고 대용량 파일과 자격 증명은 Git에서 제외한다. Docker 이미지는 데몬이 관리하는 프로젝트 외부 저장소를 사용하는 예외이며, 추가 다운로드나 외부 저장이 필요하면 먼저 승인을 받는다.
