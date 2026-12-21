# Lab 문서 목차

[프로젝트 개요](../../README.md)에서 기준 환경과 핵심 성능 결과를 확인할 수 있다.

| Lab | 상태 | 문서 및 구현 |
| --- | --- | --- |
| 01. Jetson Environment Analysis | Completed | [Jetson 환경과 시스템 자원](lab-01-jetson-environment.md) |
| 02. Native CUDA Programming | Completed | [Vector Addition 실험](../cuda_basics.md) · [CUDA 소스](../../src/cuda/vector_add.cu) |
| 03. Docker GPU Integration | Completed | [컨테이너의 GPU 접근과 연산 검증](../docker_basics.md) · [실행 스크립트](../../scripts/run_cuda_docker.sh) |
| 04. PyTorch & YOLO26n Engineering | Completed | [Lab 04 통합 페이지](lab-04-yolo26n/README.md) · [통제 벤치마크·커널 추적](../yolo_benchmark.md) · [COCO 정확도 평가](../yolo_precision_evaluation.md) |
| 05. On-Device VLM Deployment | Completed (05-A~F 완료) | [VLM 배포, 이미지 질의응답 CLI 기능 검증, 모델 구조 분석, 기준 성능 실측 및 단계별 병목 분석](lab-05-vlm-deployment/README.md) |
| 06. VLM Optimization | In Progress (06-F 완료, 06-G W8A8·32행 패딩 경로 탐색 완료, 06-H 정수 GPU 검증·행렬곱 속도 비교 완료, INT8 커널 조사 준비) | [VLM 최적화 및 성능 비교](lab-06-vlm-optimization/README.md) |

Lab 05-E의 고정 조건(Warm-up 1회, 측정 3회)에서 평균 TTFT 0.4512초, Decode 처리량 9.5486토큰/초, 요청 시간 7.0506초를 확인했다. 05-F의 1차 분석에서는 05-E 평균 전체 요청 시간 중 Decode 비중 약 93.6%와 공유 RAM 여유 감소를 확인했다. 이 값들을 기준 성능 및 1차 분석 결과로 유지한다. [05-E 측정 결과 및 한계](lab-05-vlm-deployment/README.md#lab-05-e-기준-성능-측정)

Lab 05-F의 별도 단계별 진단에서 Vision 1회, 전체 모델 및 Text Decoder 각각 64회 호출을 확인했다. 후속 Decode 관측 시간은 전체 생성 시간의 약 93.09%였으며, CUDA Allocated peak 4122.26 MiB는 첫 Text Decoder 중 기록된 전체 Allocator 사용량이다. 기존 05-E와 생성 토큰 ID가 완전히 일치했고 peak 집계 검증은 PASS였다. 이미지 처리, Prefill, Decode의 시간·메모리 비교를 완료했으며 내부 하드웨어 병목 원인과 계측 오버헤드는 미확인이다. [05-F 진단 결과 및 한계](lab-05-vlm-deployment/README.md#lab-05-f-병목-분석)

Lab 06에서는 전체 `down_proj` INT4의 반복 측정과 분석을 완료했다. 06-G의 합성 단일 레이어 W8A8·32행 패딩 GPU 비용 진단에서는 BF16 0.406840 ms, INT8 행렬곱 단독 0.212270 ms, INT8 전체 0.916550 ms, 버퍼 재사용 전체 0.747171 ms의 중앙값을 확인했다. 재사용 검증은 PASS였고 전체 지연은 약 18.48% 감소했으나 BF16보다 약 1.84배 길었다. 입력 양자화의 독립 진단 시간이 가장 컸다. 해당 경로의 탐색은 완료했으며 전체 모델 교체와 추가 최적화 구현은 진행하지 않는다. 다른 INT8 구현의 성능은 미검증이다. [06-G 실험 및 판단](lab-06-vlm-optimization/README.md#lab-06-g-단일-down_proj-int8-적용-가능성-및-속도-탐색)

06-H의 일반 SSH GPU 실행에서 무패딩 M=1 `cublasGemmEx`의 24개 정수 비교와 36개 cuBLAS 호출이 모두 통과했다. 기본·non-default Stream 및 버퍼 유지 검증도 성공했다. 후속 일반 SSH 벤치마크의 측정 전후 정확성 검증도 통과했다. 호스트 포함 중앙값은 BF16 0.33032222 ms, INT8 M32 0.182468215 ms, INT8 M1 0.37279644 ms였다. CUDA Event에서도 M1은 M32보다 약 2.04배 오래 걸렸으며 두 INT8 실행 경로의 조사 명령을 준비했다. [06-H 실험](lab-06-vlm-optimization/README.md#lab-06-h-무패딩-m1-int8-gemm-실행-검증)
