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
| 05 | On-Device VLM Deployment | VLM, Vision Encoder, LLM Inference | Completed (05-A~F 완료) | [VLM 배포](docs/labs/lab-05-vlm-deployment/README.md) |
| 06 | VLM Optimization | Quantization, Token Compression, KV Cache, TensorRT | 진행 중 — 현재 탐색 종료, 후속 실험 보류 | [VLM 최적화](docs/labs/lab-06-vlm-optimization/README.md) |

Lab 01~04는 기존 실측 결과를 근거로 완료 상태로 기록한다. Lab 01은 환경 조회, Lab 02는 네이티브 CUDA 정수 덧셈 1,025개 일치, Lab 03은 Docker 컨테이너에서 동일 GPU 연산 성공, Lab 04는 PyTorch·YOLO 추론, 통제 벤치마크와 정밀도 검증까지 완료했다. Lab 03의 실행 스크립트와 Lab 04의 새 환경 설치 스크립트 자체의 실제 실행 검증은 남아 있다.

실험별 시작점과 코드 링크는 [Lab 문서 목차](docs/labs/README.md)에서 확인할 수 있다.

## Lab 04 주요 성과

| 영역 | 확인한 결과 |
| --- | --- |
| 환경 구성 | Jetson 호환 PyTorch 설치, NumPy ABI 및 Python 의존성 문제 해결 |
| GPU 검증 | Orin에서 CUDA 행렬 곱셈과 YOLO26n 추론 성공 |
| 객체 탐지 | CPU와 GPU에서 각각 Person 4개·Bus 1개 탐지, JSON과 시각화 이미지 저장 |
| 반복 측정 | 조건별 추가 Warm-up 10회와 측정 100회, Intra-op 5 / Inter-op 6 |
| Precision Policy | IEEE FP32와 cuDNN Convolution TF32 허용 정책을 Getter로 검증하고 별도 GPU 커널 추적으로 실제 TF32 연산 확인 |
| 수치 비교 | 동일 GPU 모델과 입력으로 Raw Output 1,422,400개 원소의 오차 계산 및 최종 탐지 5/5 대응 |
| 정확도 비교 | COCO val2017 고정 표본 500장(seed=0)의 정책별 mAP 평가 완료 |

## 핵심 벤치마크 결과

YOLO26n, Batch Size 1, 실제 입력 640 × 640, FP32 Tensor, Intra-op 5 / Inter-op 6 조건에서 메모리 이미지의 `predict()` 호출을 측정했다. 최초 호출 이후 추가 Warm-up 10회와 통계용 반복 100회를 조건별로 수행했다.

| 실험 | Mean Wall-clock | P95 | CV |
| --- | ---: | ---: | ---: |
| CPU IEEE FP32 | 752.857 ms | 970.536 ms | 20.75% |
| GPU IEEE FP32 | 37.081 ms | 38.218 ms | 1.63% |
| GPU cuDNN TF32 허용 | 39.214 ms | 43.161 ms | 3.34% |

IEEE FP32에서 GPU Speedup은 약 **20.30×**였다. 당시 cuDNN Conv TF32 허용 조건의 평균 지연 시간은 GPU IEEE FP32보다 **5.75%** 높았다. 후속 커널 추적에서 실제 TF32 연산을 확인했으며, 과거 지연 시간 증가의 원인은 확정하지 못했다. 측정 경계, 단계별 시간, 출력 오차와 자원 관측은 [Lab 04-C 실험 문서](docs/yolo_benchmark.md)에 기록했다.

### VLM 기준 성능 (Lab 05-E)

Qwen3-VL-2B-Instruct를 전체 `cuda:0`에 BF16·Vision/Text SDPA로 배치하고, 배치 1, 이미지 토큰 상한 256개, 신규 생성 토큰 상한 64개, Greedy decoding 및 KV Cache 사용 조건으로 측정했다. 단일 이미지(`bus.jpg`), 전체 입력 266토큰에서 Warm-up 1회와 측정 3회를 수행했다. 시간은 Streamer와 자원 수집을 포함한 계측 성능이며 요약 통계에서 Warm-up은 제외했다.

| 지표 | 실측값 |
| --- | ---: |
| 전체 로딩 | 52.4781 s |
| 평균 TTFT | 0.4512 s |
| 평균 Decode 처리량 | 9.5486 tokens/s |
| 평균 요청 시간 | 7.0506 s |
| MemAvailable 표본 최소 (측정 3회) | 480.07 MiB |
| MemAvailable 표본 최소 (Warm-up 포함) | 455.43 MiB |

세 측정 모두 생성 토큰 및 Streamer 관측 토큰 수는 64개였으며 EOS 미도달로 `max_new_tokens` 종료했다. Warm-up 이후 CUDA Allocator 사용량의 누적 증가는 관측되지 않았다. 시스템 Swap 사용량은 증가했으며 실제 Swap I/O의 지연 시간 영향은 미확인이다. 실행 PASS와 답변 사실성은 별도로 평가한다. 측정 경계, 개별값, 요약 통계, 재현 명령 및 원본 결과는 [Lab 05-E](docs/labs/lab-05-vlm-deployment/README.md#lab-05-e-기준-성능-측정)에 기록했다.

### VLM 단계별 진단 (Lab 05-F)

05-E와 동일한 모델·입력·추론 조건에서 Warm-up 1회와 별도 진단 1회를 수행했다. 아래 시간은 모듈 hook, CUDA 동기화 및 경계별 peak 초기화를 포함한 진단값이다.

| 단계 | 호출 횟수 | 시간 합계 (s) | Allocated peak (MiB) |
| --- | ---: | ---: | ---: |
| Vision | 1 | 0.292012 | 4110.77 |
| 첫 Text Decoder | 1 | 0.200015 | 4122.26 |
| 첫 전체 모델 | 1 | 0.515987 | 4122.26 |
| 후속 Text Decoder | 63 | 5.986066 | 4108.57 |
| 후속 전체 모델 | 63 | 6.877373 | 4108.57 |

첫 전체 모델은 Vision과 첫 Text Decoder를, 후속 전체 모델은 후속 Text Decoder를 포함하므로 시간과 peak를 중복 합산하지 않는다. 후속 Decode 관측 시간은 7.150420초로 전체 생성 시간 7.681234초의 약 93.09%였다. 진단의 Allocated peak 4122.26 MiB는 첫 Text Decoder 중 기록됐으며 당시 전체 CUDA Allocator 사용량을 반영한다. 최대 Reserved는 4166 MiB, 최소 MemAvailable 표본은 568.52 MiB였다.

호출 횟수·순서 및 전체 peak 집계 검증은 PASS였고, Warm-up과 진단 모두 05-E의 모든 요청과 생성 토큰 ID 64개가 완전히 일치했다. 자원 수집 오류 기록은 없으며 정상 정리 경로와 부합한다. 실제 hook 잔존 개수와 자식 프로세스의 종료 코드는 미기록이다. 내부 하드웨어 병목 원인과 두 실행의 시간 차이 중 계측 오버헤드에 해당하는 양은 미확인이다. 기존 05-E 기준 성능을 유지하며 상세 결과는 [Lab 05-F](docs/labs/lab-05-vlm-deployment/README.md#lab-05-f-병목-분석)에 기록했다.

## TF32 연산 및 정확도 검증

별도 GPU 단일 Forward의 Nsight Compute 커널 추적에서 IEEE 정책의 TF32 연산 수는 0, TF32 허용 정책은 5,495,586,816이었다. TF32 연산 수가 양수인 커널 실행은 76/434회(17.51%)였다. 이 비율은 커널 실행 개수 기준이다. 실행 시간과 전체 연산량 중 TF32의 비율을 뜻하지 않는다. 프로파일링 시간은 성능 비교에서 제외했다. [커널 추적 상세](docs/yolo_benchmark.md#tf32-커널-추적)

COCO val2017의 고정 표본 500장(seed=0)을 두 GPU 정책으로 각각 한 번씩 평가했다. 원본 JSON의 0~1 범위 mAP는 다음과 같다.

| 지표 | GPU IEEE FP32 | GPU cuDNN Conv TF32 허용 |
| --- | ---: | ---: |
| mAP50 | 0.5743631165573708 | 0.5742889488408187 |
| mAP50-95 | 0.4179273757096047 | 0.41769404345649624 |

mAP50-95 차이(TF32 허용 − IEEE)는 **-0.0233332253 percentage points**(퍼센트포인트)였다(원시값 -0.00023333225310845362). Ultralytics 내부 평가 결과이며 공식 COCO API는 실행하지 않았다. 정책별 1회 평가에서 관측한 차이로 통계적 유의성이나 일반적인 정확도 동등성을 판단할 수 없다. [Lab 04-D 정확도 평가 상세](docs/yolo_precision_evaluation.md)

## 저장소 구성

| 경로 | 용도 |
| --- | --- |
| [docs/](docs/), [docs/labs/](docs/labs/) | 실험 문서와 Lab 목차 |
| [src/cuda/](src/cuda/), [src/yolo/](src/yolo/) | CUDA Vector Addition, YOLO 추론·반복 측정·정밀도 비교·커널 추적·정확도 평가 |
| [scripts/](scripts/), [requirements/](requirements/) | Docker·Python 환경 재현 스크립트와 주요 의존성 |
| `models/`, `.cache/`, `build/` | 로컬 모델, 입력·실험 결과, 컴파일 산출물. Git 제외 |
| `runs/` | 이전 CLI Smoke Test의 로컬 출력 |

프로젝트 외부 저장, 대용량 다운로드 및 시스템 변경은 [개발 규칙](AGENTS.md)을 따른다.

## Lab 05·06 실험 현황

[Lab 05 · VLM Deployment](docs/labs/lab-05-vlm-deployment/README.md)에서 VLM 선정, 최초 GPU 추론 및 이미지 질의응답 CLI의 실제 기능 검증을 완료했다. 두 이미지에 대한 세 실행에서 전체 모델의 CUDA 배치, BF16·Vision/Text SDPA, 이미지 토큰 최대 256개·신규 생성 토큰 최대 64개 제한 및 결과 JSON 저장을 확인했다. 세 실행 모두 PASS였으며 응답의 지시 준수와 사실성은 별도로 평가했다. Lab 05-D에서는 고정 모델 설정과 설치된 Transformers 구현의 정적 분석으로 Vision Encoder 24개 레이어, Text Decoder 28개 레이어, 2×2 공간 병합 및 DeepStack 연결 구조를 확인하고 기존 이미지 토큰 실측값과 대조했다. Lab 05-E의 기준 성능 측정을 완료했다. 정량적인 답변 정확도 평가는 미수행 상태다.

Lab 05-F의 1차 분석에서는 05-E의 평균 전체 요청 시간 중 Decode 비중 약 93.6%와 전처리·GPU 전송의 작은 비중을 확인했다. 후속 진단에서 이미지 처리, Prefill, Decode의 구간별 시간과 CUDA 메모리 비교 목표를 달성해 전체 Lab 05를 완료했다. Vision 내부 세부 연산 비용, CPU 동기화 비용, GPU 메모리 대역폭, 실제 Swap I/O 및 계측 오버헤드는 미확인이다.

[Lab 06 · VLM Optimization](docs/labs/lab-06-vlm-optimization/README.md)의 06-F에서는 BF16과 전체 `down_proj` INT4(28개) 구성별 Warm-up 1회 및 측정 3회를 완료했다. 모든 요청은 EOS 없이 64토큰 상한에 도달했다. INT4 교체 직후 CUDA Allocated는 4059.46 → 3565.96 MiB로 **493.50 MiB(약 12.16%) 감소**했다. 평균 요청 시간은 7.186 → 7.289초, TTFT는 0.461 → 0.605초, Decode 시간은 6.724 → 6.682초, Decode 처리량은 9.369 → 9.429 tokens/s였다. 요청 지연 개선은 관찰되지 않았으며 약 0.63%의 Decode 처리량 차이로 가속을 확정할 수 없다. 답변 품질 보존과 내부 병목 원인은 미검증이다. 06-F 측정·분석을 완료했다.

06-G의 합성 단일 `down_proj` GPU 재현 실험에서 W8A8·32행 패딩 경로의 CPU 정수 참조 일치 및 BF16 복원을 확인했다. 후속 [전체 경로 단계별 비용 및 버퍼 재사용 진단](docs/labs/lab-06-vlm-optimization/README.md#후속-실험-int8-전체-경로-비용-진단-및-버퍼-재사용)에서는 BF16 0.406840 ms, INT8 행렬곱 단독 0.212270 ms, INT8 전체 경로 0.916550 ms, 버퍼 재사용 전체 경로 0.747171 ms의 중앙값을 관측했다. 재사용으로 INT8 전체 경로 지연이 약 **18.48% 감소**했으나 BF16보다 약 **1.84배** 길었다. 네 입력의 버퍼 재사용 수치 검증은 모두 PASS였으며 기존 경로의 relative L2 error는 약 1.266%였다. 독립 진단에서는 입력 양자화의 시간이 가장 길었으며 해당 측정값은 전체 경로의 시간 기여율로 해석할 수 없다. 이 W8A8·32행 패딩 경로의 탐색을 완료했으며 현재 구현의 전체 모델 적용은 보류했다. 다른 전체 W8A8 경로와 실제 모델의 성능·품질은 미검증이다.

06-H에서는 일반 SSH GPU 실행으로 무패딩 M=1 `cublasGemmEx`의 INT32 정확성(24/24 PASS), cuBLAS API 성공(36/36개), 기본·non-default Stream 및 버퍼 재사용 검증을 완료했다. 후속 일반 SSH 행렬곱 속도 비교도 완료했다. 호스트 포함 중앙값은 BF16 0.33032222 ms, INT8 M32 0.182468215 ms, INT8 M1 0.37279644 ms였다. CUDA Event에서도 M1은 M32보다 약 2.04배 오래 걸렸다. 기존 Nsight Compute 보고서에서 M32와 M1이 서로 다른 커널을 실행했고 M1이 더 느렸음을 확인했다. 프로파일링 시간은 일반 벤치마크 통계와 별도의 진단값이다. Tensor Core 사용 여부와 내부 병목의 인과관계는 미확인이다. [06-H 실험](docs/labs/lab-06-vlm-optimization/README.md#lab-06-h-무패딩-m1-int8-gemm-실행-검증) · [커널 추적 상세](docs/labs/lab-06-vlm-optimization/m1-int8-research.md#06-h-nsight-compute-실제-실행-경로-분석)

이번 INT8 탐색은 해당 구현과 실험 조건에서의 결과로 마무리했다. 다른 INT8 구현과 추가 최적화 가능성은 미확인이다.

[06-I 품질 평가 기반 이미지 토큰 예산 비교](docs/labs/lab-06-vlm-optimization/quality-baseline.md)의 GPU 비교 실행·결과 분석을 완료했다. 평가셋 10개 CPU 사전 검증과 Q01·Q09의 BF16/INT4 GPU Smoke를 완료한 뒤, 256토큰 상한의 BF16·전체 down_proj INT4 및 BF16 128·64토큰 상한에서 각각 전체 10개 질문이 PASS이고 모든 응답은 EOS로 종료됐다. 256 INT4는 BF16 대비 요청 종료 CUDA Allocated가 493.5 MiB 감소했으며 평균 요청 시간 10.2%, TTFT 55.6% 증가 및 Decode 처리량 2.8% 감소가 관측됐다. BF16 256/128/64의 평균 실제 이미지 토큰은 224.5/117.0/55.8개, 평균 요청 시간은 1.745/1.521/1.192초, TTFT는 0.347/0.276/0.193초, Decode 처리량은 9.588/9.705/9.681 tokens/s였다. 평균 생성 길이는 14.2/12.9/10.6개, 최대 요청 Peak Allocated는 4125.6/4099.9/4087.6 MiB였다. 입력 축소에 따른 TTFT 감소와 생성 길이 감소가 함께 관측됐으며 Decode 연산 가속은 미확정이다. 64에서 OCR Q09의 첫 단어가 달라지고 Q10은 누락된 두 번째 단어를 출력했다. 사람 정답 확정·채점 및 구성별 통제된 반복 측정은 미수행이다. 딥엑스 준비를 위해 현재 탐색을 종료했다. Lab 06 전체 상태는 **진행 중 — 현재 탐색 종료, 후속 실험 보류**다.
