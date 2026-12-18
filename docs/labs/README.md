# Lab 문서 목차

[프로젝트 개요](../../README.md)에서 기준 환경과 핵심 성능 결과를 확인할 수 있다.

| Lab | 상태 | 문서 및 구현 |
| --- | --- | --- |
| 01. Jetson Environment Analysis | Completed | [Jetson 환경과 시스템 자원](lab-01-jetson-environment.md) |
| 02. Native CUDA Programming | Completed | [Vector Addition 실험](../cuda_basics.md) · [CUDA 소스](../../src/cuda/vector_add.cu) |
| 03. Docker GPU Integration | Completed | [컨테이너의 GPU 접근과 연산 검증](../docker_basics.md) · [실행 스크립트](../../scripts/run_cuda_docker.sh) |
| 04. PyTorch & YOLO26n Engineering | Completed | [Lab 04 통합 페이지](lab-04-yolo26n/README.md) · [통제 벤치마크·커널 추적](../yolo_benchmark.md) · [COCO 정확도 평가](../yolo_precision_evaluation.md) |
| 05. On-Device VLM Deployment | In Progress (05-A~E 완료, 05-F 진행 중) | [VLM 배포, 이미지 질의응답 CLI 기능 검증, 모델 구조 분석, 기준 성능 실측 및 1차 병목 분석](lab-05-vlm-deployment/README.md) |
| 06. VLM Optimization | Planned | [VLM 최적화 및 성능 비교 계획](lab-06-vlm-optimization/README.md) |

Lab 05-E의 고정 조건(Warm-up 1회, 측정 3회)에서 평균 TTFT 0.4512초, Decode 처리량 9.5486토큰/초, 요청 시간 7.0506초를 확인했다. Lab 05-F는 Decode 시간 비중 약 93.6%와 공유 RAM 여유 감소를 확인했으며, Vision/Prefill의 개별 시간 및 단계별 메모리 비교가 남아 있다. Lab 06의 우선 검토 후보는 Decode 비용과 공유 RAM 여유다. [측정 결과 및 한계](lab-05-vlm-deployment/README.md#lab-05-e-기준-성능-측정)
