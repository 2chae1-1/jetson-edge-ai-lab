# Lab 문서 목차

[프로젝트 개요](../../README.md)에서 기준 환경과 핵심 성능 결과를 확인할 수 있다.

| Lab | 상태 | 문서 및 구현 |
| --- | --- | --- |
| 01. Jetson Environment Analysis | Completed | [Jetson 환경과 시스템 자원](lab-01-jetson-environment.md) |
| 02. Native CUDA Programming | Completed | [Vector Addition 실험](../cuda_basics.md) · [CUDA 소스](../../src/cuda/vector_add.cu) |
| 03. Docker GPU Integration | Completed | [컨테이너의 GPU 접근과 연산 검증](../docker_basics.md) · [실행 스크립트](../../scripts/run_cuda_docker.sh) |
| 04. PyTorch & YOLO26n Engineering | Completed | [Lab 04 통합 페이지](lab-04-yolo26n/README.md) · [통제 벤치마크·커널 추적](../yolo_benchmark.md) · [COCO 정확도 평가](../yolo_precision_evaluation.md) |
| 05. On-Device VLM Deployment | Completed (05-A~F 완료) | [VLM 배포, 이미지 질의응답 CLI 기능 검증, 모델 구조 분석, 기준 성능 실측 및 단계별 병목 분석](lab-05-vlm-deployment/README.md) |
| 06. VLM Optimization | In Progress (06-F INT4 비교 완료, 06-G W8A8·32행 패딩 경로 탐색 완료, 06-H 무패딩 M=1 실행·정확성·성능·커널 추적 완료, 06-I 256토큰 상한 Smoke 완료/전체 평가 미실행) | [VLM 최적화 및 성능 비교](lab-06-vlm-optimization/README.md) |

Lab 05-E의 고정 조건(Warm-up 1회, 측정 3회)에서 평균 TTFT 0.4512초, Decode 처리량 9.5486토큰/초, 요청 시간 7.0506초를 확인했다. 05-F의 1차 분석에서는 05-E 평균 전체 요청 시간 중 Decode 비중 약 93.6%와 공유 RAM 여유 감소를 확인했다. 이 값들을 기준 성능 및 1차 분석 결과로 유지한다. [05-E 측정 결과 및 한계](lab-05-vlm-deployment/README.md#lab-05-e-기준-성능-측정)

Lab 05-F의 별도 단계별 진단에서 Vision 1회, 전체 모델 및 Text Decoder 각각 64회 호출을 확인했다. 후속 Decode 관측 시간은 전체 생성 시간의 약 93.09%였으며, CUDA Allocated peak 4122.26 MiB는 첫 Text Decoder 중 기록된 전체 Allocator 사용량이다. 기존 05-E와 생성 토큰 ID가 완전히 일치했고 peak 집계 검증은 PASS였다. 이미지 처리, Prefill, Decode의 시간·메모리 비교를 완료했으며 내부 하드웨어 병목 원인과 계측 오버헤드는 미확인이다. [05-F 진단 결과 및 한계](lab-05-vlm-deployment/README.md#lab-05-f-병목-분석)

Lab 06-F에서는 전체 `down_proj` 28개의 INT4 비교를 완료했다. 교체 직후 CUDA Allocated는 약 493.5 MiB 감소했으며 전체 요청 속도 개선은 확인되지 않았다. [06-F 비교 결과](lab-06-vlm-optimization/README.md#lab-06-f-bf16과-전체-down_proj-int4-성능-비교)

06-G의 합성 단일 레이어 W8A8·32행 패딩 GPU 비용 진단에서는 BF16 0.406840 ms, INT8 행렬곱 단독 0.212270 ms, INT8 전체 0.916550 ms, 버퍼 재사용 전체 0.747171 ms의 중앙값을 확인했다. 재사용 검증은 PASS였고 전체 지연은 약 18.48% 감소했으나 BF16보다 약 1.84배 길었다. 입력 양자화의 독립 진단 시간이 가장 컸다. 해당 경로의 탐색은 완료했으며 현재 구현의 전체 모델 적용은 보류했다. 다른 INT8 구현의 성능은 미검증이다. [06-G 실험 및 판단](lab-06-vlm-optimization/README.md#lab-06-g-단일-down_proj-int8-적용-가능성-및-속도-탐색)

06-H의 일반 SSH GPU 실행에서 무패딩 M=1 `cublasGemmEx`의 정수 정확성 24/24 PASS와 cuBLAS 호출 36/36 성공을 확인했다. 기본·non-default Stream 및 버퍼 유지 검증도 성공했다. 후속 일반 SSH 벤치마크의 측정 전후 정확성 검증도 통과했다. 호스트 포함 중앙값은 BF16 0.33032222 ms, INT8 M32 0.182468215 ms, INT8 M1 0.37279644 ms였다. CUDA Event에서도 M1은 M32보다 약 2.04배 오래 걸렸으며 기존 Nsight Compute 보고서에서 서로 다른 두 INT8 커널의 실제 실행과 M1의 더 긴 GPU 실행 시간을 확인했다. 프로파일링 시간은 별도의 진단값이며 Tensor Core 사용 여부와 내부 병목의 인과관계는 미확인이다. [06-H 실험](lab-06-vlm-optimization/README.md#lab-06-h-무패딩-m1-int8-gemm-실행-검증) · [커널 추적 상세](lab-06-vlm-optimization/m1-int8-research.md#06-h-nsight-compute-실제-실행-경로-분석)

이번 INT8 탐색의 결론은 해당 구현 및 실험 조건에 한정한다. Lab 06 전체는 진행 중이며 다음 단계는 [06-I 품질 평가 기반 이미지 토큰 예산 비교](lab-06-vlm-optimization/quality-baseline.md)로 선정했다. 1단계에서는 이미지 토큰 상한 256에서 BF16과 전체 down_proj INT4의 품질 기준선을 준비했다. 평가셋 10개와 실행·채점·집계 구현의 CPU 사전 검증 및 Q01·Q09의 BF16/INT4 GPU Smoke를 완료했다. 두 구성 모두 PASS였으며 전체 10개 항목 GPU 평가와 사람 채점은 미실행 상태다.
