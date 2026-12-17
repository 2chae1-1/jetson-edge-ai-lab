# Jetson Edge AI Inference Lab

An educational lab for running AI inference on a Jetson and measuring how CUDA, TensorRT, and model choices affect performance. The lab will cover YOLO object detection, lightweight vision-language models, and webcam input.

## Target environment

| Component | Target |
| --- | --- |
| Hardware | NVIDIA Jetson Orin Nano Super 8GB |
| OS | Ubuntu 22.04.5 LTS (ARM64) |
| JetPack | 6.2.1 (L4T 36.4.4) |
| CUDA | 12.6 |
| TensorRT | 10.3.0 |
| Python | 3.10.12 |
| Available storage at project start | 34 GB |

## Planned architecture

| Paths | Purpose |
| --- | --- |
| `configs/`, `docker/`, `scripts/` | Configuration, isolated environments, and repeatable execution |
| `src/cuda/`, `src/detection/`, `src/tensorrt/` | CUDA experiments, YOLO inference, and TensorRT optimization |
| `src/vlm/`, `src/web/` | Lightweight vision-language inference, webcam capture, and web interface |
| `models/`, `data/`, `logs/`, `results/` | Local weights, test media, execution logs, and benchmark output |
| `benchmarks/`, `tests/`, `docs/` | Benchmark scripts, tests, and experiment documentation |

## 진행 상태

- [x] Step 3: 네이티브 CUDA의 실제 GPU 연산 검증 완료. 사용자가 VSCode 일반 SSH 터미널에서 Orin GPU(컴퓨트 기능 8.7), CUDA 런타임 12.6 및 1,025개 GPU 결과와 CPU 계산의 일치를 확인했다. 기존 Codex 샌드박스 실패 기록과 환경 비교는 [CUDA 실행 기록](docs/cuda_basics.md)을 참고한다.
- [x] Step 4: Docker 기반 CUDA GPU 연동 실습 완료. Docker 28.2.2와 NVIDIA Container Runtime, `nvcr.io/nvidia/l4t-cuda:12.6.11-runtime` 이미지(2.09GB)에서 Orin GPU(컴퓨트 기능 8.7), CUDA 런타임 12.6 및 1,025개 GPU 결과와 CPU 계산의 일치를 사용자가 확인했다. 실행 후 남은 컨테이너도 없었다. [Docker 실습 문서](docs/docker_basics.md)와 [실행 스크립트](scripts/run_cuda_docker.sh)를 참고한다. 새 스크립트의 실제 GPU 실행은 일반 SSH 터미널에서 사용자가 확인한다.

## Roadmap

1. Set up an isolated environment and run a CUDA experiment that verifies GPU execution.
2. Establish a YOLO baseline on local test images and videos.
3. Optimize YOLO with TensorRT and compare latency and throughput under the same conditions.
4. Evaluate a lightweight vision-language model on the Jetson.
5. Integrate webcam input and a web interface, then measure end-to-end performance.
