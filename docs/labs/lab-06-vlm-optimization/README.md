# Lab 06. VLM Optimization

**상태 · 진행 중 — 현재 탐색 종료, 후속 실험 보류**

[Lab 05](../lab-05-vlm-deployment/README.md)의 VLM 기준선에 최적화를 적용하고, Jetson Orin Nano Super에서 메모리·지연 시간·답변 품질의 변화를 비교한다. 적용 범위는 선정 모델과 Runtime의 연산 지원에 따라 결정한다.

| Sub Lab | 기술 | 실험 계획 |
| --- | --- | --- |
| 06-A | FP16 | 지원되는 구간의 Half Precision Inference와 메모리·지연 시간 변화 확인 |
| 06-B | INT8 / INT4 | 가중치 및 활성화의 정밀도 설정별 Quantization 적용 가능성과 품질 변화 비교 |
| 06-C | Vision Token Compression | Vision Token 수를 줄였을 때 Prefill 비용과 이미지 질의응답 품질 비교 |
| 06-D | KV Cache | 컨텍스트·생성 길이가 증가할 때 Cache의 메모리 사용량과 Decode 속도 분석 |
| 06-E | TensorRT | Vision Encoder 또는 LLM 서브그래프의 변환 가능성과 엔진 실행 범위 확인 |
| 06-F | Comparative Benchmark | 같은 이미지, 질문, 생성 조건에서 BF16과 전체 `down_proj` 28개 INT4의 반복 측정 및 분석 완료 |
| 06-G | INT8 단일 Linear | W8A8·32행 패딩 CUDA 적용 가능성, 전체 경로 비용 및 버퍼 재사용 검증 완료 |
| 06-H | 무패딩 M=1 INT8 GEMM | `cublasGemmEx` GPU 실행·INT32 정확성, 세 행렬곱 속도 비교 및 두 INT8 커널 보고서 분석 완료 |
| 06-I | 품질 평가 기반 이미지 토큰 예산 비교 | [GPU 비교 실행·결과 분석 완료 (BF16·INT4 256 및 BF16 128·64), 사람 정답 확정·채점 및 반복 측정 미수행](quality-baseline.md) |

06-F의 전체 `down_proj` INT4 비교 측정과 분석을 완료했다. 교체 직후 CUDA Allocated는 약 493.5 MiB 감소했으며 전체 요청 속도 개선은 확인되지 않았다. 06-B의 INT4 가중치 적용 가능성은 해당 28개 Linear에서 확인했다. 06-G에서는 합성 단일 레이어 W8A8·32행 패딩 경로의 GPU 재현 측정, 단계별 비용 진단 및 고정 버퍼 재사용 검증을 완료했다. 재사용으로 INT8 전체 경로의 중앙값이 약 18.5% 감소했으나 BF16보다 약 1.84배 길었다. 해당 경로의 탐색은 완료했으며 현재 구현의 전체 모델 적용은 보류했다. 06-H에서는 무패딩 M=1의 정수 정확성(24/24 PASS), 같은 실행의 행렬곱 성능 비교 및 실제 커널 추적을 완료했다. M1이 M32보다 느렸으며 Tensor Core 사용 여부와 내부 병목의 인과관계는 미확인이다. FP16, 정량적 답변 품질 비교, Vision Token Compression의 추가 구현, KV Cache 길이별 분석 및 TensorRT 변환·실행 검증 목표는 보류했다.

[06-I 품질 평가 기반 이미지 토큰 예산 비교](quality-baseline.md)의 GPU 비교 실행·결과 분석을 완료했다. 평가셋 10개 CPU 사전 검증과 Q01·Q09의 BF16/INT4 GPU Smoke를 완료한 뒤, 256토큰 상한의 BF16·전체 down_proj INT4 및 BF16 128·64토큰 상한에서 각각 전체 10개 질문이 PASS이고 모든 응답은 EOS로 종료됐다. 256 INT4는 BF16 대비 요청 종료 CUDA Allocated가 493.5 MiB 감소했으며 평균 요청 시간 10.2%, TTFT 55.6% 증가 및 Decode 처리량 2.8% 감소가 관측됐다. BF16 256/128/64의 평균 실제 이미지 토큰은 224.5/117.0/55.8개, 평균 요청 시간은 1.745/1.521/1.192초, TTFT는 0.347/0.276/0.193초, Decode 처리량은 9.588/9.705/9.681 tokens/s였다. 평균 생성 길이는 14.2/12.9/10.6개, 최대 요청 Peak Allocated는 4125.6/4099.9/4087.6 MiB였다. 입력 축소에 따른 TTFT 감소와 생성 길이 감소가 함께 관측됐으며 Decode 연산 가속은 미확정이다. 64에서 OCR Q09의 첫 단어가 달라지고 Q10은 누락된 두 번째 단어를 출력했다. 사람 정답 확정·채점 및 구성별 통제된 반복 측정은 미수행이다. 딥엑스 준비를 위해 현재 탐색을 종료했다. Lab 06 전체 상태는 **진행 중 — 현재 탐색 종료, 후속 실험 보류**다.

## π₀.₅ Lightweighting 경험과 연결

이전 π₀.₅ Lightweighting 프로젝트의 W8A8 / INT8 Quantization, Structured FFN Pruning, Vision Token Compression, Vision Feature 분석 경험을 실험 설계에 참고한다. W8A8은 가중치와 활성화에 모두 8비트 정밀도를 적용하는 구성이며, VLM에서 이를 사용할 수 있는지는 연산과 Runtime 지원에 따라 확인한다. Structured FFN Pruning과 Vision Feature 분석은 이전 프로젝트의 경험이다. 표의 항목은 이 저장소의 향후 VLM 실험이다.

동일한 데이터와 생성 조건으로 TTFT, Tokens/sec, RAM과 답변 품질을 비교한다. 최적화 구성을 한 번에 하나씩 바꿔 효과를 확인하고, 실행 중 자원 관측과 Runtime 로그를 근거로 병목 변화를 해석한다.

## Lab 06-F. BF16과 전체 down_proj INT4 성능 비교

**상태 · 측정·분석 완료 (2026-12-18)**

[Lab 05-E](../lab-05-vlm-deployment/README.md#lab-05-e-기준-성능-측정)의 지표와 측정 방법을 사용해 새 BF16 기준선과 Text Decoder 28개 `mlp.down_proj`의 INT4 가중치 구성을 비교한다. 06-E의 [통합 검증 원본](../../../results/vlm/int4_vlm_all_down_proj_smoke_test/run-pa5__bfd/result.json)에서는 대상 28개 교체, CUDA 생성 및 원본 가중치 참조 해제를 확인했다. 교체 전후 CUDA Allocated 감소량은 493.5 MiB였다. 두 구성 모두 EOS 없이 64토큰 상한에 도달했으며, 생성 ID의 첫 불일치는 여덟 번째 신규 토큰에서 발생했다. 해당 실행에는 유한값 검사와 동기화가 포함되어 있다.

### 실험 조건 및 실행

Jetson Orin Nano Super 8GB의 기존 `.venv-vlm` 환경(PyTorch 2.8.0, Transformers 4.57.6, CUDA 12.6 빌드)을 사용한다. 모델은 Qwen/Qwen3-VL-2B-Instruct의 리비전 `89644892e4d85e24eaac8bacfd4f463576704203`이며, 05-E의 `.cache/samples/bus.jpg`(SHA-256 검증)와 고정 한국어 질문을 사용한다. BF16 로딩, CUDA 장치, SDPA, 배치 1, 이미지 최대 256토큰, 생성 최대 64토큰, Greedy decoding, KV Cache 및 오프라인 조건을 공유한다. INT4 구성은 해당 28개 Linear만 기존 그룹 크기 128, inner K tiles 2 양자화 방식으로 교체하며 활성값은 BF16이다.

일반 SSH 터미널에서 프로젝트 루트로 이동한 뒤 BF16 명령을 실행한다. 프로세스 종료 후 INT4 명령을 실행한다. 각 프로세스는 모델 및 Processor를 한 번 로딩하고 Warm-up 1회와 측정 3회를 수행한다.

```bash
./.venv-vlm/bin/python -B src/vlm/benchmark.py --variant bf16 --warmup 1 --runs 3
./.venv-vlm/bin/python -B src/vlm/benchmark.py --variant int4-all-down-proj --warmup 1 --runs 3
```

### 구현 및 기록

- INT4 구성은 Warm-up 전에 [06-E 교체 구현](../../../src/vlm/int4_vlm_smoke_test.py)을 재사용하여 대상 이름·개수·원본 가중치 해제 및 나머지 파라미터·Buffer를 검증한다. `quantization.total_s`는 대상 사전 검증부터 양자화와 설치 검증 완료까지의 경과 시간이다.
- 두 구성에서 동일한 [일반 벤치마크](../../../src/vlm/benchmark.py)의 Streamer, 요청 및 생성 시간 경계, 200ms 자원 수집 경로를 사용한다. 모듈별 hook, 유한값 검사 및 단계별 진단 동기화는 Warm-up과 측정에 사용하지 않는다. 기존 요청 경계의 CUDA 동기화는 유지한다.
- `loading`, `quantization`(INT4), `requests`에 CUDA Allocated, Reserved 및 각 peak를 기록한다. 교체 구간은 기존 교체 함수의 비중첩 메모리 peak 집계를 사용하며 요청마다 기존 방식으로 peak를 초기화한다. Reserved는 이전 구간에서 확보한 캐시를 포함할 수 있다.
- 요청별 TTFT, Generate, Decode, 요청 시간, Decode Tokens/sec, 신규 토큰 ID·개수, EOS 및 종료 사유, 응답, MemAvailable 표본 최소값, Swap 사용량 표본 최대값을 기록한다. 성공한 측정 3회의 시간 지표를 집계하며 Warm-up은 제외한다.
- 결과는 `results/vlm/benchmark/compare-bf16-*/` 및 `compare-int4-all-down-proj-*/`의 새 디렉터리에 각각 `result.json`, `resource_samples.csv`, `tegrastats.log`로 저장된다. 기존 05-E의 [원본](../../../results/vlm/benchmark/run-d_22rnmd/result.json)과 06-E 원본을 유지한다.

### 사전 검증

`./.venv-vlm/bin/python -I -B -S`의 `compile()`로 VLM Python 파일 8개의 구문을 검사했다. 기존 Streamer·시간 계산·자원 수집·요청 측정 및 집계 함수의 AST 일치, 기존 및 신규 CLI 인자 전달, 잘못된 구성·진단 중복·반복 횟수 거부, INT4 대상 28개와 모듈 import를 표준 라이브러리로 확인했다. 도움말 및 `git diff --check`도 통과했다. 사전 검증 당시 PyTorch 모델 로딩, CUDA 실행 및 신규 벤치마크 결과 생성은 미수행이었다.

### 실제 측정 결과

2026-12-18 UTC 기준 BF16은 08:18:26, INT4는 08:20:49에 실행을 시작했다. 두 원본의 모델 ID·리비전, 이미지 경로·SHA-256, 질문, 라이브러리 버전 및 공통 생성 조건이 일치했다. 이미지 크기는 810 × 1080, SHA-256은 `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63`이며 질문은 "이 이미지에 어떤 내용이 보이는지 한국어로 간단히 설명해 주세요."였다. 모든 요청의 실제 이미지 토큰 수는 234개, 전체 입력 토큰 수는 266개였다.

- 의존성 기록은 PyTorch 2.8.0, Torchvision 0.23.0, Transformers 4.57.6, accelerate 1.11.0, huggingface-hub 0.36.0, safetensors 0.7.0, tokenizers 0.22.2, Pillow 11.3.0이다.
- 두 실행 모두 `PASS`이며 GPU는 `Orin`, native BF16 지원은 `true`, 파라미터·Buffer의 장치와 출력 장치는 `cuda:0`으로 기록됐다. Vision과 Text Attention 모두 SDPA였으며 Offload는 사용하지 않았다.
- BF16의 교체 대상은 0개였다. INT4는 `model.language_model.layers.0.mlp.down_proj`부터 `model.language_model.layers.27.mlp.down_proj`까지 고유한 28개 이름이 설정, 사전 검증의 예상·발견 목록, 실제 교체 목록 및 개별 결과에서 일치했다. `target_validation`, `replacement`, `quantization` 모두 `PASS`였으며 각 교체의 설치, 원본 모듈·가중치 참조 해제, 기타 파라미터 및 Buffer 검증을 확인했다.

#### 요청별 생성 결과

원본의 `requests`는 index 1인 Warm-up 1회와 index 2~4인 측정 3회로 구분된다. 두 구성 모두 측정 시도·성공 횟수는 3/3회이며 `summary`의 통계에는 Warm-up이 제외됐다. 아래 각 행은 두 구성에 공통으로 기록된 종료 조건이다.

| 구분 (JSON index) | BF16 생성 / 관측 토큰 | INT4 생성 / 관측 토큰 | EOS 도달 (양쪽) | 종료 사유 (양쪽) | 상태 (양쪽) |
| --- | ---: | ---: | --- | --- | --- |
| Warm-up (1) | 64 / 64 | 64 / 64 | false | `max_new_tokens` | PASS |
| 측정 1 (2) | 64 / 64 | 64 / 64 | false | `max_new_tokens` | PASS |
| 측정 2 (3) | 64 / 64 | 64 / 64 | false | `max_new_tokens` | PASS |
| 측정 3 (4) | 64 / 64 | 64 / 64 | false | `max_new_tokens` | PASS |

모든 요청에서 `token_limit_reached=true`이며 두 구성의 생성 길이는 동일하다. 각 구성 내부에서는 Warm-up과 측정 3회의 생성 ID 64개 및 응답 문장이 각각 일치했다. BF16과 INT4 사이의 첫 생성 ID 불일치는 모든 요청에서 여덟 번째 신규 토큰이며, 마지막 ID는 각각 13과 56419였다. BF16은 마드리드의 전기 버스와 주변 사람들을 설명했고 INT4는 전기 버스와 표기 문구를 설명하다 문장 중간에서 종료했다. 답변 내용의 차이가 관측됐으며 사실성, 지시 준수 및 전반적인 품질 보존은 정량적으로 평가하지 않았다.

#### 요청 시간 및 처리량

각 구성의 측정 3회로 산술 평균과 최소~최대 범위를 다시 계산했으며 JSON `summary.metrics`와 일치했다. 요청 시간은 전처리 시작부터 응답 처리 완료까지, TTFT는 요청 시작부터 첫 토큰 관측까지, Decode는 첫 토큰부터 마지막 토큰 관측까지의 시간이다. Decode Tokens/sec는 신규 토큰 64개 중 첫 토큰을 제외한 63개를 Decode 시간으로 나눈 값이다. 로딩과 양자화는 요청 시간에 포함되지 않는다.

| 지표 | BF16 평균 | BF16 최소~최대 | INT4 평균 | INT4 최소~최대 |
| --- | ---: | ---: | ---: | ---: |
| 요청 시간 (s) | 7.186 | 7.112~7.323 | 7.289 | 7.224~7.383 |
| TTFT (s) | 0.461 | 0.393~0.584 | 0.605 | 0.558~0.675 |
| Generate (s) | 7.157 | 7.090~7.282 | 7.239 | 7.194~7.289 |
| Decode (s) | 6.724 | 6.717~6.738 | 6.682 | 6.665~6.706 |
| Decode Tokens/sec | 9.369 | 9.350~9.379 | 9.429 | 9.394~9.453 |

Warm-up 요청 시간은 BF16 13.633초, INT4 12.183초였다. 모델·Processor 전체 로딩 시간은 각각 52.273초(모델 50.536초, Processor 1.711초), 53.120초(모델 51.388초, Processor 1.709초)였다. INT4의 추가 교체·검증 시간(`quantization.total_s`)은 3.192초였다.

#### CUDA 메모리

모든 수치는 원본 바이트 값을 2²⁰으로 나눈 MiB 단위다. `cuda_after.allocated_bytes`와 `reserved_bytes`는 구간 종료 시점의 값이며, `max_allocated_bytes`와 `max_reserved_bytes`는 해당 구간의 peak다. 두 로딩 시작 시 Allocated/Reserved와 각 peak는 모두 0이었다. INT4 양자화는 BF16 모델 로딩 완료 직후에 시작했고, Warm-up은 각 구성의 준비가 완료된 시점에 시작했다.

| 구성 / 구간 | 종료 Allocated | 종료 Reserved | Allocated peak | Reserved peak |
| --- | ---: | ---: | ---: | ---: |
| BF16 로딩 | 4059.46 | 4090.00 | 4059.46 | 4090.00 |
| INT4 구성의 BF16 로딩 (교체 전) | 4059.46 | 4088.00 | 4059.46 | 4088.00 |
| INT4 양자화·교체 | 3565.96 | 4294.00 | 4224.08 | 4294.00 |
| BF16 Warm-up | 4068.59 | 4170.00 | 4121.56 | 4170.00 |
| INT4 Warm-up | 3575.09 | 4338.00 | 3628.52 | 4338.00 |
| BF16 측정 3회 (각 요청 동일) | 4068.59 | 4170.00 | 4121.56 | 4170.00 |
| INT4 측정 3회 (각 요청 동일) | 3575.09 | 4338.00 | 3628.52 | 4338.00 |

INT4 교체 직전·직후 Allocated는 **4059.46 → 3565.96 MiB**로 감소했다. 절감량은 517,472,256 bytes(**493.50 MiB**, 약 **12.16%**)이며 기록된 예상 가중치 저장량 감소와 실제 Allocated 감소가 일치했다. 교체 중 Allocated peak는 4224.08 MiB였다. 양자화 기록의 경계 30개와 비중첩 구간 29개, 구간별 `peak_verified=true` 및 전체 peak의 최댓값 집계를 대조했으며 `memory_errors`는 빈 목록이었다.

요청 구간 peak는 매 요청 시작 시 초기화됐으며 측정 3회에서 각 구성의 시작·종료 Allocated 및 Reserved가 동일하게 유지됐다. 추론 중 Allocated peak는 BF16 4121.56 MiB, INT4 3628.52 MiB로 약 493.04 MiB 감소했다. 추론 Reserved peak는 4170 → 4338 MiB로 168 MiB 증가했다. 양자화와 추론의 Reserved에는 Allocator가 확보한 캐시가 포함될 수 있다. 전체 실행에서 관측된 최대 Allocated는 BF16 4121.56 MiB(요청), INT4 4224.08 MiB(교체 구간)였다.

#### 시스템 RAM, Swap 및 자원 수집

`MemAvailable`은 시스템의 가용 RAM, Swap은 시스템 사용량, RSS는 프로세스의 상주 메모리 표본이다. 측정 3회 행은 해당 요청들의 최소 또는 최대를 취한 값이다. 단위는 MiB이며 표본 간의 순간적인 최솟값·최댓값은 미확인이다.

| 구성 / 구간 | MemAvailable 표본 최소 | Swap 사용 표본 최대 | RSS 표본 최대 |
| --- | ---: | ---: | ---: |
| BF16 로딩 | 1277.91 | 1217.50 | 2046.67 |
| INT4 구성의 BF16 로딩 | 1193.99 | 1401.00 | 2557.44 |
| INT4 양자화·교체 | 878.51 | 1404.00 | 968.61 |
| BF16 Warm-up | 631.28 | 1282.00 | 1313.55 |
| INT4 Warm-up | 465.36 | 1465.75 | 1428.89 |
| BF16 측정 3회 | 615.46 | 1303.25 | 1335.53 |
| INT4 측정 3회 | 458.77 | 1461.50 | 1454.81 |

기록된 RSS High Water Mark 표본 최대는 BF16 2053.29 MiB, INT4 2560.68 MiB였다. INT4에서 Allocated는 감소했으나 측정 중 MemAvailable 표본 최소는 더 낮았고 Swap 사용량 표본 최대는 더 높았다. 두 프로세스의 실행 시점과 로딩 단계부터 Swap 사용량이 달랐으므로 시스템 RAM·Swap 차이를 양자화의 단독 효과로 확정할 수 없다.

자원 수집은 양쪽 모두 200ms 간격으로 요청됐고, `resource_collection.errors`는 빈 객체였다. 전체 수집에서 RAM 표본은 BF16 486개, INT4 496개, GPU 표본은 각각 499개와 508개였다. 전체 평균 수집 간격은 RAM 213.21/212.25ms, GPU 206.96/206.87ms(BF16/INT4)였으며 최대 간격은 RAM 3531.24/2691.23ms, GPU 3508.71/2662.17ms였다. 측정 3회의 RAM 표본은 108/109개, GPU 유효 표본은 105/107개였고 파싱 실패 GPU 표본은 양쪽 0개였다. 측정 중 GPU 사용률 표본 최대는 양쪽 99%였다. 원본 디렉터리에 `resource_samples.csv`와 `tegrastats.log`가 존재한다. 실제 Swap I/O, 수집 프로세스의 종료 코드 및 표본 사이의 자원 변화는 미확인이다.

### 결과 분석 및 한계

- 비교 조건과 생성 길이가 동일한 상태에서 INT4의 교체 직후 Allocated 및 추론 Allocated peak 감소를 관찰했다. 교체 구간의 높은 Allocated peak와 Reserved 증가도 관찰됐으며 시스템 공유 RAM 여유 개선은 확인되지 않았다.
- 평균 요청 시간은 7.186초에서 7.289초로 약 1.43% 증가했고 TTFT 평균도 증가했다. 요청 지연 개선은 관찰되지 않았다.
- 평균 Decode 처리량 차이는 약 +0.63%이며 측정 3회에서 관측된 차이로 연산 가속을 확정할 수 없다. 단일 이미지 및 질문, 최대 64토큰 조건의 결과이며 생성 ID와 응답 내용도 달라졌다.
- 정량적 답변 품질 보존, 더 긴 컨텍스트에서의 KV Cache 비용, 내부 GPU 커널·메모리 대역폭 병목 원인, 실제 Swap I/O 영향, 계측 오버헤드 및 다른 실행 순서에서의 재현성은 미검증이다. GPU 실행 및 교체 상태의 PASS는 기록으로 확인했으며 별도의 커널 추적은 수행하지 않았다.
- 잠재적 위험으로 교체 구간의 임시 메모리 peak, 공유 RAM 부족과 Swap, 응답 길이 상한에 따른 품질 평가의 제한, 수집 간격의 편차가 남아 있다.

### 원본 결과 및 검증

- [BF16 원본 result.json](../../../results/vlm/benchmark/compare-bf16-w7pxf56u/result.json)
- [전체 down_proj INT4 원본 result.json](../../../results/vlm/benchmark/compare-int4-all-down-proj-8007a537/result.json)

두 JSON의 기록된 실행 명령은 위 재현 명령과 일치한다. 결과 검토에서 측정 구분, 생성 길이·종료 조건, 교체 대상 및 상태, CUDA 메모리 구간, 시간 평균·범위, 자원 요약을 대조했다. 06-F의 반복 측정 및 결과 분석을 완료했다. 기존 06-E 통합 검증은 INT4 교체·CUDA 생성에 관한 기록이며, Lab 06 계획의 TensorRT 변환·엔진 실행 목표 달성 여부는 미확인이다.

## Lab 06-G. 단일 down_proj INT8 적용 가능성 및 속도 탐색

**상태 · Completed (합성 단일 레이어 W8A8·32행 패딩 경로 GPU 재현 측정, 비용 진단 및 버퍼 재사용 검증 완료, 2026-12-20 현지 시간)**

### 실험 목적 및 배경

Qwen3-VL Text Decoder의 `mlp.down_proj`와 동일한 가중치 형상 `[2048, 6144]`, 배치 1 Decode에서의 입력 형상 `[1, 6144]`를 대상으로 W8A8의 적용 가능성과 지연 시간을 확인한다. 해당 형상의 합성 BF16 가중치와 입력을 사용하며 bias는 신규 구현에서 생략한다. W8A8은 가중치의 출력 채널별 scale과 입력 행별 동적 scale을 사용해 두 Tensor를 INT8로 변환하고, 정수 내적을 INT32로 누산한 뒤 scale을 곱해 BF16으로 복원한다.

PyTorch 2.8.0의 CUDA `_int_mm` 구현은 첫 번째 행렬의 행 수가 16보다 커야 한다. 배치 1의 입력을 32개 행으로 zero padding한 뒤, 결과의 첫 번째 행만 사용하면 원하는 출력 형태를 얻을 수 있다. 연산 행 수와 중간 결과의 크기가 증가하므로 이 경로의 지연 시간을 확인할 필요가 있다. 해당 제한과 INT32 할당 및 CUDA 호출은 [PyTorch 2.8.0 Blas.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/Blas.cpp#L943-L987)에서 확인했다.

### 사용자 제공 SSH 탐색 측정 결과

아래 결과는 사용자가 일반 SSH 터미널에서 확인해 전달한 수치다. Jetson Orin Nano Super, PyTorch 2.8.0, CUDA 12.6, `.venv-vlm` 환경에서 `torch._int_mm`을 실행한 결과 M=1은 `self.size(0) > 16` 제한으로 실패했고 M=32는 CUDA 실행 및 INT32 출력값 검증에 성공했다. 원본 실행 명령, 탐색 입력의 seed·분포, 정확한 scale dtype·양자화 범위, 각 라운드의 첫 실행 경로, 전력 모드·클럭·온도는 제공되지 않았다.

합성 단일 레이어 측정에서 가중치 양자화는 사전에 수행했고 INT8 측정에는 입력 양자화, 32행 zero padding, 행렬곱, BF16 복원을 포함했다. Warm-up은 20회, 라운드당 100회, 총 3라운드이며 BF16과 INT8의 측정 순서를 교대했다. CUDA 동기화를 포함한 `perf_counter` 묶음 측정의 호출당 평균 시간이다.

| 측정 경로 (ms/호출) | 1라운드 | 2라운드 | 3라운드 | 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| BF16 Linear (M=1) | 0.4205 | 0.4099 | 0.4121 | 0.4121 |
| INT8 전체 경로 (M=1 → M=32) | 0.8991 | 0.9019 | 0.9001 | 0.9001 |
| INT8 행렬곱 단독 (M=32) | 미측정 | 미측정 | 미측정 | 미측정 |

- BF16/INT8 전체 경로 중앙값의 속도비는 약 **0.458배**이며 INT8 전체 경로 시간은 BF16의 약 2.18배였다.
- 출력 relative L2 error는 **0.012658**이었다. 이 오차는 합성 입력의 레이어 출력에 대한 관측값이다.
- 사용자 제공 기록을 [ssh-exploration.json](../../../results/vlm/int8_linear_check/ssh-exploration.json)에 저장했다. 미제공 수치와 명령은 `null`로 기록했다. 기존 저장소의 `/results/` Git 제외 정책을 따른다.

### 재현 구현 및 실험 환경

[int8_linear_check.py](../../../src/vlm/int8_linear_check.py)는 기존 INT4 실험과 프로젝트 경로·오프라인 설정 및 Tensor 규격·수치 오차 검사 함수를 공유한다. Python 3.10.12, PyTorch 2.8.0(CUDA 12.6, Git 버전 `3a67bf9c620e8958a1677e68779be08eb34dafa3`)이 있는 `.venv-vlm` 환경에서 추가 패키지 없이 실행한다.

신규 구현은 CUDA RNG seed 42로 표준정규 BF16 가중치와 입력을 순서대로 생성한다. 가중치와 입력의 각 행에서 `scale = max(abs(x)) / 127`을 FP32로 구하고, 영벡터의 scale은 1로 설정한다. `round(x / scale)`을 [-127, 127] 범위로 제한한 INT8 Tensor를 사용한다. 가중치 INT8 변환 및 전치 view 준비는 Warm-up 전에 수행하고 입력 scale은 전체 경로에서 매 호출 계산한다. 준비된 Tensor의 shape, dtype, device, stride 및 저장 크기를 기록한다. 탐색 측정의 RNG 및 양자화 세부 구현은 미확인이므로 신규 구현의 조건을 고정한 재현 실험으로 정의한다.

| 측정 경로 | 포함 연산 |
| --- | --- |
| `bf16` | `[1, 6144]` BF16 입력 × BF16 가중치 전치, BF16 출력 |
| `int8_matmul` | 사전 양자화된 `[32, 6144]` × `[6144, 2048]` INT8 `_int_mm` 호출, `[32, 2048]` INT32 출력 |
| `int8_full` | 입력 FP32 scale 계산 및 INT8 양자화, 32행 zero padding, `_int_mm`, 첫 행 선택, FP32 scale 적용, BF16 출력 변환 |

측정 전에 M=1 직접 호출 결과를 기록하고, M=32의 CUDA INT32 출력 첫 행 전체를 CPU INT32 정수 내적 참조와 정확히 비교한다. INT8 정수 범위에서 누산 절댓값은 최대 `6144 × 127²`로 INT32 범위 내다. 나머지 31행의 입력과 출력이 0인지 검사한다. 전체 경로가 INT32 결과에 scale을 적용한 BF16 출력과 일치하는지 확인하고 BF16 기준 출력과의 MAE, RMSE, 최대 절대 오차, relative L2 error 및 유한값 여부를 기록한다. 오차 수치의 허용 기준은 아직 정의하지 않았다.

각 경로에 대해 Warm-up 20회 후 라운드당 100회씩 총 3라운드를 실행한다. 측정 순서는 BF16 → 행렬곱 → 전체 경로, 전체 경로 → 행렬곱 → BF16, BF16 → 행렬곱 → 전체 경로다. 각 묶음 전후 CUDA 동기화 및 `perf_counter_ns`로 묶음 경과 시간과 호출당 평균 시간을 기록하고 경로별 중앙값·속도비를 계산한다. 행렬곱 단독 시간에도 PyTorch 호출과 출력 할당 등 호스트 측 비용이 포함될 수 있다. 전체 경로에서 단독 시간을 뺀 값은 부가 처리 비용을 추정하는 참고값이다.

일반 SSH 터미널에서 저장소 루트로 이동한 후 아래 명령을 실행한다.

```bash
cd /home/linux/jetson-edge-ai-lab
./.venv-vlm/bin/python -B src/vlm/int8_linear_check.py
```

시도마다 `results/vlm/int8_linear_check/run-*/result.json`에 실행 명령, 시간, Python·PyTorch·CUDA 버전, GPU·compute capability·native BF16, 조건, 검증 상태, 경로별 묶음 시간과 중앙값·속도비, 수치 오차를 기록한다. 실패 시에도 실패 단계와 예외를 저장한다. 실험은 CUDA 접근을 요구하며 CPU 참조는 정수 출력의 수치 검사에만 사용한다. 신규 실행 결과 디렉터리는 기존 INT4 및 사용자 탐색 결과와 구분된다.

### 실제 GPU 재현 측정 결과

일반 SSH에서 위 명령을 실행한 [원본 result.json](../../../results/vlm/int8_linear_check/run-jjtjgxvw/result.json)을 검토했다. 실행 시작은 2026-12-21 00:44:24 UTC(현지 2026-12-20 19:44:24 EST), 종료는 00:44:27 UTC였고 `status=COMPLETED`, `stage=완료`, `int8_cuda_execution_success=true`로 기록됐다. Python 3.10.12, PyTorch 2.8.0(Git 버전 `3a67bf9c620e8958a1677e68779be08eb34dafa3`), CUDA 12.6 빌드, Linux 5.15.148-tegra/aarch64 환경에서 `cuda_available=true`, GPU `Orin`, compute capability 8.7, `native_bf16=true`였다. `allow_bf16_reduced_precision_reduction=true`도 기록됐다.

- CUDA 입력·가중치·scale과 각 출력의 dtype, 형상, 장치 및 저장 크기가 구현 조건과 일치했다. INT8 가중치는 12 MiB, BF16 가중치는 24 MiB이며 가중치 scale은 8 KiB이다. 전치 가중치는 원래 INT8 가중치의 비연속 view(stride `[1, 6144]`)다.
- M=1 직접 `_int_mm`은 `self.size(0) needs to be greater than 16, but got 1`로 실패했고 `expected_m_limit=true`가 기록됐다. M=32의 INT32 출력 `[32, 2048]`은 `cuda:0`에 있으며 CPU INT32 참조와 첫 행이 정확히 일치했다. 입력·출력의 나머지 31행은 모두 0이었다.
- BF16 기준 및 INT8 전체 경로의 복원 출력은 각각 `[1, 2048]` BF16 CUDA Tensor였다. `full_matches_int32_restore=true`, `all_finite=true`이며 실행 수준의 `error_type`, `error` 키는 없다. M=1 제한은 예상한 탐색 오류로 기록됐다.

| 수치 오차 (BF16 기준 대비 INT8 복원) | 관측값 |
| --- | ---: |
| MAE | 0.7913979887962341 |
| RMSE | 1.0148070178112965 |
| 최대 절대 오차 | 4.0 |
| relative L2 error | 0.01265832010667811 (약 1.266%) |
| 기준 출력 L2 norm | 3628.042484463299 |

`RMSE × √2048 / reference_l2_norm`으로 relative L2 error를 재계산한 값이 원본과 일치한다. MAE와 최대 절대 오차의 관계도 `MAE ≤ RMSE ≤ max_abs_error`를 만족한다. 원본에는 개별 출력의 원소 값이 저장되지 않아 오차 지표 자체의 독립 재계산에는 원래 Tensor를 재생성해야 한다.

조건은 CUDA seed 42, 표준정규 BF16 합성 입력·가중치, bias 없음, 대칭 W8A8, INT8 범위 [-127, 127], FP32 scale·INT32 누산이다. 각 경로 Warm-up 20회, 라운드당 100회, 총 3라운드 및 정방향·역방향·정방향 순서가 구현과 일치했다. 가중치 양자화는 측정 전 준비됐고 Profiler와 TunableOp는 비활성화됐다. 다음은 묶음 전후의 CUDA 동기화와 `perf_counter_ns`를 사용한 호출당 **묶음 평균**의 라운드별 값 및 세 평균의 중앙값이다.

| 경로 (ms/호출) | 1라운드 | 2라운드 | 3라운드 | 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| BF16 Linear (M=1) | 0.56041394 | 0.41851152 | 0.42168472 | 0.42168472 |
| INT8 행렬곱 단독 (M=32) | 0.21705340 | 0.29057394 | 0.21444533 | 0.21705340 |
| INT8 전체 경로 | 0.85221959 | 0.78450014 | 0.88496440 | 0.85221959 |

원본의 9개 `elapsed_ms`를 100으로 나눈 호출당 평균, 각 경로의 중앙값 및 두 속도비를 재계산해 저장된 수치와 대조했다. BF16/INT8 행렬곱 단독은 **1.942769475161412배**, BF16/INT8 전체 경로는 **0.4948075882648978배**이고 INT8 전체 경로 시간은 BF16의 약 **2.021배**였다. 행렬곱 단독에는 출력 INT32 Tensor 할당 및 Python/PyTorch 호출 비용이 포함될 수 있다. 전체 경로와 단독 행렬곱 중앙값의 차이는 0.63516619 ms이며 서로 다른 묶음의 차이다. 후속 비용 진단에서 입력 양자화·패딩·행렬곱·복원의 독립 측정값을 비교했다.

BF16 1라운드와 INT8 행렬곱 2라운드의 시간이 다른 두 라운드보다 길었다. 전력 모드·클럭·온도와 커널별 시간은 기록되지 않아 변동 원인 및 Tensor Core 사용 여부는 미확인이다. 합성 레이어에서 확인한 CUDA 실행·정수 정확성과 속도비는 실제 모델의 품질 또는 Decode 처리량을 확정하는 근거로 사용하지 않는다.

### 기존 환경에서 가능한 대안 검토

설치된 PyTorch의 `torch._C._dispatch_has_kernel_for_dispatch_key`와 `torchgen/packaged/ATen/native/native_functions.yaml`, `torch/_meta_registrations.py` 및 CUDA·TensorRT 헤더를 조회했다. `_int_mm`과 `_int_mm.out`은 CPU/CUDA 직접 커널이 등록되어 있고 `_weight_int8pack_mm`은 CPU 커널만 등록되어 있다. `_scaled_mm`에는 CUDA 커널이 등록되어 있으나 Meta 구현에서 입력 dtype을 FP8 또는 FP4로 제한한다. 이 환경에서 06-G 당시 검토한 대안은 다음과 같다.

| 후보 | 설치 환경 및 판단 |
| --- | --- |
| `_int_mm.out`, 패딩 크기 조정, CUDA Graph | 현 PyTorch에서 `_int_mm.out` CUDA 등록과 `torch/cuda/graphs.py`의 `CUDAGraph` 구현을 확인했다. 후속 단일 레이어 실험에서 출력·입력 버퍼 재사용의 실행 및 수치 일치를 검증했다. M 제한을 만족하는 더 작은 패딩, 고정 형상 Graph capture·replay의 지원 및 효과는 미검증이다. [CUDA Graph 공식 문서](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs) |
| `_weight_int8pack_mm` / W8A16 | 로컬 Meta 함수의 입력은 FP32/FP16/BF16이고 가중치는 INT8이다. 현 빌드에 CUDA 직접 커널이 없어 해당 연산으로 GPU 가중치 전용 양자화를 바로 적용하기 어렵다. Eager 복원 후 BF16 Linear는 기존 Tensor 연산으로 구현 가능하며 가중치 복원 시간과 메모리 비용 검증이 필요하다. [PyTorch 구현 논의](https://github.com/pytorch/pytorch/issues/158849) |
| `_scaled_mm` | 로컬 Meta 구현은 FP8 또는 FP4 입력만 허용하므로 W8A8 INT8 경로로 사용할 수 없다. [PyTorch 2.8.0 Meta 구현](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_meta_registrations.py) |
| cuBLAS / cuBLASLt 직접 호출 또는 CUDA 커널 | PyTorch 2.8.0의 `int8_gemm`은 cuBLASLt INT8 입력·INT32 누산 경로를 구성한다. `nvcc`, `cublas_api.h`, `cublasLt.h`, `libcublas.so.12`, `libcublasLt.so.12`가 시스템에 존재한다. `cublasGemmEx`/`cublasLtMatmul` 직접 호출이나 작은 M 전용 CUDA 커널로 PyTorch 호출 제약 및 패딩 부담을 줄일 가능성을 검토했다. 후속 06-H에서 cublasGemmEx의 M=1 실행·정확성·행렬곱 성능을 확인했으며, 무패딩 전체 W8A8 경로와 다른 후보의 성능은 미검증이다. [PyTorch CUDABlas.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/cuda/CUDABlas.cpp#L1947) · [CUDA 12.6 cuBLAS 문서](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublasgemmex) |
| TorchAO / bitsandbytes / `torch.compile` | `.venv-vlm`에서 `torchao`, `bitsandbytes`, `triton`을 찾지 못했다. `torch.compile` API는 존재하고 로컬 `torch/utils/_triton.py`는 Triton import로 패키지 유무를 확인한다. TorchAO 양자화 및 Triton 기반 Inductor GPU 융합을 현재 설치 상태에서 검증하기 어려우며 별도 설치·호환성 확인이 필요하다. [TorchAO GPU 양자화 튜토리얼](https://docs.pytorch.org/tutorials/unstable/gpu_quantization_torchao_tutorial.html) · [PyTorch Compiler 문서](https://docs.pytorch.org/docs/stable/torch.compiler.html) |
| TensorRT INT8 | 시스템에서 TensorRT 10.3.0 헤더, `libnvinfer.so.10`, `trtexec`를 확인했다. `.venv-vlm`에는 `tensorrt`, `torch_tensorrt`, `onnx` 모듈이 없다. 기존 C++ API는 후보이며 설치된 `NvInfer.h`의 Q/DQ scale은 빌드 시점 상수 조건을 가진다. 현재 입력별 동적 scale W8A8과 동일한 경로를 구현하려면 별도 설계가 필요하다. INT8 단일 레이어 엔진 생성, GPU 실행 및 정확도·속도는 미검증이다. [TensorRT 10.3 개발자 가이드](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/pdf/TensorRT-Developer-Guide.pdf) |

### 실행 환경 차이 및 판단

- VLM Python 파일의 구문 검사, 신규 CLI 도움말, 합성 소형 CPU Tensor의 대칭 양자화·영벡터·zero padding·정수 누산과 BF16 복원 산술, 사용자 제공 JSON의 중앙값·속도비 재계산을 확인했다.
- 이전 Codex 실행 환경에서 CUDA 초기화 시 `NvRmMemInitNvmap failed`와 CUDA unknown error가 발생했다. `torch.cuda.is_available()`은 `False`였으며 신규 스크립트의 환경 확인 실패와 오류 JSON 생성은 확인했다. [실패 기록](../../../results/vlm/int8_linear_check/run-yurtsetw/result.json)에는 GPU 시간이나 수치 오차가 없다. 일반 SSH 재현 실행으로 CUDA 장치·정수 참조 검증·경로별 시간 및 오차를 확인했다.
- 일반 SSH 탐색 및 재현 측정에서 INT8 전체 경로 지연이 BF16보다 길었다. 행렬곱 단독에 상대적인 시간 여유가 관측돼 버퍼 재사용 및 동적 양자화·출력 복원의 비용을 후속 실험에서 진단했다.
- 합성 입력의 상대 오차와 속도로 실제 모델 Decode 처리량이나 답변 품질을 추정할 수 없다. 실제 가중치·활성값에서의 오차, 시간, 품질 및 Tensor Core 사용은 미확인이다. 반복 입력에 따른 캐시·온도·클럭의 영향과 비공개 PyTorch 연산의 버전별 제약도 남아 있다. 추가 의존성 설치, 시스템 설정 변경 없이 이번 검토를 수행했다.

### 후속 실험. INT8 전체 경로 비용 진단 및 버퍼 재사용

기존 합성 레이어 형상, 가중치·활성값 정밀도 및 양자화 설정을 유지하고 `--diagnose-costs` 옵션으로 네 단계의 비용을 진단한다. 기존 양자화, 패딩, 복원 연산을 공유하며 동일 실행에서 고정 버퍼 재사용 구성도 측정한다. Python 호출 구조와 측정 순서가 소폭 변경되므로 새 실행 내부의 비교를 우선 사용한다.

| 진단 단계 | 측정 경계 | 검토한 개선 방법 |
| --- | --- | --- |
| `input_quantization` | BF16 → FP32, 절댓값 최대 감소 연산, 동적 scale, 나눗셈·반올림·clamp·INT8 변환 | FP32 임시 Tensor 및 연산 호출 감소, 커널 융합 (미구현) |
| `padding` | 준비된 INT8 첫 행으로 M=32 패딩 Tensor 생성 | `padding_reuse`에서 한 번 0으로 초기화한 버퍼의 첫 행만 매 호출 복사 |
| `matmul` | 준비된 입력·가중치 `_int_mm` 및 INT32 출력 할당 | `matmul_reuse`에서 `_int_mm.out`으로 고정 INT32 출력 재사용, 패딩 크기 조정 (미구현) |
| `output_restore` | 준비된 INT32 결과의 첫 행 선택, FP32 변환·두 scale 곱셈, BF16 변환 | FP32 임시 Tensor·scale 곱셈 호출 감소 및 복원 융합 (미구현) |

기존 설치의 PyTorch native 함수 정의에서 `_int_mm.out`의 CPU/CUDA 커널 선언을 확인했다. 재사용할 입력 INT8 버퍼 크기는 192 KiB(`[32, 6144]`), INT32 출력 버퍼는 256 KiB(`[32, 2048]`)로 합계 448 KiB이다. 버퍼 초기화·할당은 Warm-up 전에 수행한다. 매 호출 입력 양자화와 scale 계산, 첫 행 복사, 행렬곱 및 BF16 복원은 유지한다. 고정 형상과 순차 실행을 전제로 원래 입력, 영벡터, 부호 및 크기를 바꾼 입력, 원래 입력 순서로 기존 패딩·INT32 출력·BF16 복원값과 일치하는지 비교하고 두 버퍼 주소가 유지되는지 검사한다. 다른 행 수나 여러 Stream에서 같은 버퍼를 동시에 사용할 경우에는 별도 상태 관리가 필요하다.

측정은 다음 두 구간으로 진행한다.

1. 일반 벤치마크는 기존 `bf16`, `int8_matmul`, `int8_full` 및 신규 `int8_full_reuse`를 경로별 Warm-up 20회, 라운드당 100회, 총 3라운드(정방향·역방향·정방향)로 측정한다. 전체 경로 호출 내부에 단계별 동기화나 타이머를 삽입하지 않는다. `timing_batches`, `timing_summary`에 원본 묶음 시간, 중앙값, 기존 전체 경로 대비 재사용 속도비 및 BF16 대비 재사용 속도비를 기록한다.
2. 단계별 진단은 일반 벤치마크 이후 준비된 중간 Tensor를 사용해 여섯 단계(기존 네 단계와 재사용 패딩·행렬곱)를 독립 묶음으로 측정한다. 단계별 Warm-up 20회, 라운드당 100회, 총 3라운드(정방향·역방향·정방향)를 실행하고 `stage_diagnostics.batches`, `stage_diagnostics.median_ms_per_call`에 기록한다. 두 측정 모두 묶음 전후 CUDA 동기화 및 `perf_counter_ns`를 사용한다. 독립 단계 호출에는 Python 및 할당 비용이 포함될 수 있고, 중간 Tensor 재사용과 캐시·연산 제출 방식이 실제 연속 경로와 다르므로 단계별 시간의 합을 전체 경로 지연이나 정확한 비중으로 해석할 수 없다.

일반 SSH 터미널의 프로젝트 루트에서 실행한다.

```bash
cd /home/linux/jetson-edge-ai-lab
./.venv-vlm/bin/python -B src/vlm/int8_linear_check.py --diagnose-costs
```

결과는 새 `results/vlm/int8_linear_check/run-*/result.json`에 생성되며 `buffer_reuse.checks`에서 재사용 검증 결과를 확인한다. 일반 경로의 `int8_full`과 `int8_full_reuse` 중앙값을 비교해 개선 효과를 판단하고, 단계별 진단값으로 비용이 큰 연산과 재사용 효과를 살펴본다.

사전 검증에서 기존 `.venv-vlm`의 PyTorch 2.8.0을 사용해 `_int_mm.out`의 CUDA 디스패치 등록을 확인했다. CPU 소형 합성 Tensor(N=16, K=32, M=1/32)의 기존 및 신규 경로에서 INT32 결과·BF16 복원 일치, 네 입력의 버퍼 재사용 검증, 라운드 순서와 일반·단계별 결과 구조를 검사했다. CPU 검사는 CUDA 동기화 호출을 대체하고 반복 횟수를 축소해 실행했으며 성능 결과로 기록하지 않았다. CLI 도움말도 확인했다.

#### 실제 GPU 실행 및 정확성 검증

[비용 진단 원본 result.json](../../../results/vlm/int8_linear_check/run-iczn3m4b/result.json)을 검토했다. 일반 SSH에서 위 명령을 2026-12-21 01:01:05 UTC(현지 2026-12-20 20:01:05 EST)에 실행했고 01:01:10 UTC에 종료됐다. `status=COMPLETED`, `stage=완료`, `int8_cuda_execution_success=true`, `cost_diagnostics_enabled=true`이며 실행 수준의 `error_type`, `error`는 기록되지 않았다.

- Python 3.10.12, PyTorch 2.8.0(Git 버전 `3a67bf9c620e8958a1677e68779be08eb34dafa3`), CUDA 12.6 빌드, Linux 5.15.148-tegra/aarch64, GPU `Orin`(compute capability 8.7), `cuda_available=true`, `native_bf16=true`, `allow_bf16_reduced_precision_reduction=true`가 이전 GPU 재현 실행과 일치했다. 모든 기록된 Tensor와 버퍼는 `cuda:0`에 있으며 형상·dtype·저장 크기 역시 구현 조건과 일치했다.
- 합성 BF16 가중치 `[2048, 6144]` 및 입력 `[1, 6144]`, CUDA seed 42, 표준정규 분포, bias 없음, 대칭 W8A8([-127, 127]), FP32 scale·INT32 누산·BF16 복원 등 기존 조건이 유지됐다. 일반 경로와 독립 진단은 각각 Warm-up 20회, 라운드당 100회, 총 3라운드이며 정방향·역방향·정방향 순서와 묶음 전후 CUDA 동기화 및 `perf_counter_ns` 측정이 확인됐다. 가중치 양자화 및 고정 버퍼 초기화·할당은 측정 전에 수행했고 Profiler와 TunableOp는 비활성화했다.
- M=1의 직접 `_int_mm`은 이전과 같은 행 수 제한 오류로 실패했다(`expected_m_limit=true`). M=32의 CUDA INT32 출력 첫 행은 CPU 정수 참조와 정확히 일치했으며 패딩된 입력·출력의 나머지 31행은 모두 0이었다. `full_matches_int32_restore=true`, `all_finite=true`가 기록됐다.
- 기준 BF16 대비 기존 INT8 전체 경로의 MAE 0.7913979887962341, RMSE 1.0148070178112965, 최대 절대 오차 4.0, relative L2 error 0.01265832010667811(약 1.266%), 기준 출력 L2 norm 3628.042484463299로 이전 GPU 실행의 정확성 기록과 모두 일치했다. RMSE와 기준 출력 L2 norm으로 relative L2 error의 일관성도 확인했다. 개별 출력 원소와 실제 모델 품질에 대한 오차 허용 기준은 미확인이다.

버퍼 재사용 검증은 `buffer_reuse.status=PASS`였고 네 입력 각각의 패딩 Tensor, INT32 출력, BF16 복원 출력이 일반 경로와 정확히 일치했다. 네 호출에 대한 두 버퍼 주소 유지 여부도 모두 참으로 기록됐다.

| 검증 입력 | 패딩 입력 일치 | INT32 출력 일치 | BF16 복원 일치 | 버퍼 주소 유지 |
| --- | --- | --- | --- | --- |
| `original` | PASS | PASS | PASS | PASS |
| `zero` | PASS | PASS | PASS | PASS |
| `negative_half` | PASS | PASS | PASS | PASS |
| `original_again` | PASS | PASS | PASS | PASS |

입력 INT8 버퍼는 196608 bytes(192 KiB), INT32 출력 버퍼는 262144 bytes(256 KiB)로 계획한 합계 448 KiB와 일치한다. 이는 두 버퍼의 Tensor 저장 크기이며 CUDA Allocator와 시스템 공유 RAM의 전체 사용량 변화는 측정하지 않았다.

#### 일반 전체 경로 벤치마크 결과

`timing_batches`의 호출당 묶음 평균과 `timing_summary`의 중앙값이다. 전체 경로에는 동적 입력 양자화, 패딩 준비 또는 첫 행 복사, INT8 행렬곱, 첫 행 선택 및 BF16 복원이 모두 포함된다.

| 측정 경로 (ms/호출) | 1라운드 | 2라운드 | 3라운드 | 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| BF16 Linear | 0.41055177 | 0.40457984 | 0.40684003 | 0.40684003 |
| INT8 행렬곱 단독 | 0.21226992 | 0.32220029 | 0.21149230 | 0.21226992 |
| INT8 전체 경로 | 0.98549143 | 0.80901151 | 0.91655017 | 0.91655017 |
| INT8 전체 경로 (버퍼 재사용) | 0.75063523 | 0.74717085 | 0.74310903 | 0.74717085 |

| 중앙값 기준 속도비 | 값 |
| --- | ---: |
| BF16 / INT8 행렬곱 단독 | 1.9166164946969404배 |
| BF16 / INT8 전체 경로 | 0.4438818990126857배 |
| 기존 INT8 전체 / 재사용 전체 | 1.2266942293051182배 |
| BF16 / 재사용 전체 | 0.5445073640118588배 |

재사용 전체 경로는 세 라운드 모두 기존 INT8 전체 경로보다 짧았다. 중앙값 감소량은 0.16937932 ms이며 `(0.91655017 - 0.74717085) / 0.91655017 × 100`으로 계산한 상대 감소율은 **약 18.48%**다. 같은 실행에서 기존 INT8 전체 경로는 BF16의 약 2.25배, 버퍼 재사용 전체 경로는 약 **1.84배**의 시간이 걸렸다. 준비된 INT8 행렬곱 단독에서 약 1.92배의 속도비가 관측됐으나 이 W8A8 전체 경로의 BF16 대비 지연 개선은 관측되지 않았다.

#### 독립 단계 비용 진단 결과

일반 벤치마크를 마친 뒤 준비된 중간 Tensor를 사용해 독립적으로 측정한 `stage_diagnostics.batches` 및 `stage_diagnostics.median_ms_per_call`의 값이다.

| 진단 단계 (ms/호출) | 1라운드 | 2라운드 | 3라운드 | 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| 입력 양자화 | 0.44007032 | 0.45886998 | 0.43668146 | 0.44007032 |
| 패딩 | 0.08078272 | 0.08573000 | 0.08276323 | 0.08276323 |
| 행렬곱 | 0.29947098 | 0.21520565 | 0.31187885 | 0.29947098 |
| 출력 복원 | 0.17936347 | 0.17962972 | 0.18111294 | 0.17962972 |
| 패딩 버퍼 재사용 | 0.03826621 | 0.03827325 | 0.03928510 | 0.03827325 |
| 행렬곱 출력 버퍼 재사용 | 0.31529267 | 0.27920666 | 0.21482900 | 0.27920666 |

- 입력 양자화의 중앙값(0.44007032 ms)은 독립 진단 단계 중 가장 컸으며 세 라운드에서 일관되게 가장 길었다.
- 패딩 버퍼 재사용의 중앙값은 0.08276323 → 0.03827325 ms로 약 53.76% 감소했으며 세 라운드 모두 시간이 감소했다. 행렬곱 출력 버퍼 재사용의 중앙값은 0.29947098 → 0.27920666 ms였으나 1·2라운드에서는 오히려 시간이 길어 일관된 개별 가속은 확인되지 않았다.
- 일반 벤치마크의 행렬곱 단독 중앙값은 0.21226992 ms였지만 독립 행렬곱 진단에서는 0.29947098 ms로 관측됐다. 독립 반복의 중간 Tensor 재사용, 캐시, 호출·할당 비용, 실행 순서 및 GPU 상태에 따른 차이가 있을 수 있다. **독립 단계 시간은 합산하거나 전체 경로 지연의 기여율로 해석하지 않는다.** 두 버퍼의 재사용에 따른 전체 경로 개선은 일반 벤치마크의 중앙값 비교로 판단했으며 각 버퍼의 개선 기여량은 미검증이다.

#### 실험 완료 범위 및 한계

- 원본 JSON에서 실험 명령·환경·정확성 기록 및 측정 경계를 구현과 대조했다. 일반 경로 4개와 독립 진단 6개의 총 30개 묶음 경과 시간을 100으로 나눈 호출당 평균, 10개 중앙값과 4개 속도비를 재계산해 모두 일치함을 확인했다. 네 입력의 16개 버퍼 재사용 검사도 모두 참이었다. 기존 탐색·실패·재현 결과와 비용 진단 원본을 SHA-256 대조로 보존했다.
- 일반 SSH 탐색, GPU 재현 측정, M=32 정수 연산·BF16 복원 검증, 비용 진단 및 고정 버퍼 재사용의 GPU 실행·성능 검증으로 **06-G의 합성 단일 레이어 W8A8·32행 패딩 경로 탐색을 완료했다.** 현재 경로는 버퍼 재사용 후에도 BF16보다 느려 해당 구현의 전체 모델 적용을 보류했다.
- 해당 결과의 적용 범위는 Jetson Orin의 PyTorch 2.8.0/CUDA 12.6 환경, 고정 M=1 입력과 32행 패딩, 합성 `down_proj` 형상, 대칭 동적 W8A8 구현 및 측정 조건에 한정한다. 06-G에서는 실제 모델의 INT8 가중치·활성값, 전체 모델 Decode 성능·메모리·답변 품질, 다른 양자화와 행렬곱 구현, 작은 M 전용 커널, CUDA Graph·커널 융합·직접 cuBLAS 호출·TensorRT INT8 실행을 검증하지 않았다. 직접 cuBLAS 호출의 무패딩 M=1 행렬곱은 06-H에서 별도로 검증했다.
- 잠재적 위험 및 해석의 한계는 합성 입력 반복에 따른 캐시 효과, GPU 전력 모드·클럭·온도 미제어, 3라운드 측정의 변동, 고정 버퍼의 상주 메모리 및 동시 접근 시 상태 관리, PyTorch 비공개 연산의 버전별 제약이다. 커널별 실행 및 Tensor Core 사용, 메모리 대역폭, 정확한 계측 오버헤드는 미확인이다.

## Lab 06-H. 무패딩 M=1 INT8 GEMM 실행 검증

**상태 · Completed (무패딩 M=1 GPU 실행·정수 정확성·행렬곱 성능 비교·커널 추적 완료, 2026-12-20 현지 시간)**

### 실험 목적 및 환경

[M=1 INT8 조사 및 실험 설계](m1-int8-research.md)의 첫 후보인 `cublasGemmEx` 직접 호출을 구현했다. Decode의 M=1 입력에서 패딩 없는 INT8 정수 곱의 CUDA 실행 및 INT32 결과 정확성을 확인하는 실험이다. 06-G의 완료 상태와 측정 기록을 보존한다. 입력은 직접 생성한 INT8 Tensor이며 이번 단계는 양자화·복원 및 지연 시간 측정 이전의 정수 연산 검증이다.

기존 Jetson Orin(SM 8.7)의 `.venv-vlm` Python 3.10.12, PyTorch 2.8.0(CUDA 12.6 빌드), 시스템 cuBLAS 12.6.1.4를 사용한다. [int8_m1_gemmex_check.py](../../../src/vlm/int8_m1_gemmex_check.py)는 Python 표준 라이브러리 `ctypes`로 `/usr/local/cuda/lib64/libcublas.so.12`를 로딩하고, 설치된 `cublas_api.h`와 `library_types.h`의 함수 인자와 enum을 명시한다. 추가 패키지나 별도 확장 컴파일은 필요하지 않다.

### 구현 및 검증 조건

| 검증 형상 | 가중치 W | 입력 x | 출력 y | BLAS `m, n, k` | `lda, ldb, ldc` |
| --- | --- | --- | --- | --- | --- |
| 소형 | `[16, 32]` | `[1, 32]` | `[1, 16]` | 16, 1, 32 | 32, 32, 16 |
| 목표 down_proj | `[2048, 6144]` | `[1, 6144]` | `[1, 2048]` | 2048, 1, 6144 | 6144, 6144, 2048 |

cuBLAS는 기본 column-major 형식을 사용한다. row-major `W[N,K]`의 저장소를 column-major `A[K,N]`으로 해석하고 `transa=CUBLAS_OP_T`를 적용한다. 입력 저장소는 column-major `B[K,1]`(`transb=CUBLAS_OP_N`), 출력 저장소는 column-major `C[N,1]`로 해석하며 동일 메모리의 PyTorch 출력 형상은 `[1,N]`이다. 두 입력 타입은 `CUDA_R_8I`, 누산은 `CUBLAS_COMPUTE_32I`, 출력은 `CUDA_R_32I`이고 `CUBLAS_GEMM_DEFAULT`, host pointer mode, INT32 `alpha=1`, `beta=0`을 지정한다. 두 형상의 leading dimension은 4의 배수이며 실제 Tensor의 주소 정렬·형상·dtype·장치·연속성을 검사한다. [cuBLAS 12.6.2 GemmEx 공식 문서](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublasgemmex)

- CPU seed 42의 [-127, 127] 균등 정수 입력·가중치를 생성하고 가중치 두 행에 반대 부호의 경계값을 배치한다. 목표 형상의 양수 경계 입력에서 첫 출력 참조는 99,096,449로 FP32가 정확하게 표현할 수 없는 정수값이다. 누산 절댓값 최대치는 `6144 × 127² = 99,096,576`으로 INT32 범위 내다. CPU INT32 내적을 참조로 준비한다.
- 각 형상에 대해 CUDA 기본 Stream 및 신규 non-default Stream에서 검증한다. 해당 PyTorch Stream을 활성화한 상태에서 현재 장치와 Stream을 확인하고 `cublasSetStream_v2`로 handle에 연결한 뒤 `cublasGetStream_v2` 반환값과 비교한다.
- 각 Stream에서 `original`, `zero`, `negative`, `positive_limit`, `negative_limit`, `original_again` 순으로 입력을 교체한다. 같은 입력·출력 버퍼에 GPU 입력 복사, GEMM, 출력 snapshot 복사를 연속 제출하고 호출 사이에 명시적인 동기화를 수행하지 않는다. 제출을 마친 뒤 해당 Stream을 동기화하고 6개 INT32 출력 전체를 CPU 참조와 비교한다. 따라서 전체 성공 시 2개 형상 × 2개 Stream × 6개 입력의 24개 정수 비교가 모두 정확히 일치해야 한다.
- cuBLAS API마다 반환 코드·상태명·오류 문자열을 기록한다. 개별 형상 및 Stream 실패 시 해당 오류와 성공했던 제출 목록을 보존하고 다른 형상·Stream의 실행도 시도한다. 비교 실패 시 불일치 개수, 최초 불일치 채널과 참조·실제 값, 최대 절대 차이를 기록한다. 제출된 CUDA 작업은 Tensor 수명이 끝나기 전에 동기화하며 cuBLAS handle은 종료 시 해제한다.

### 일반 SSH 실행 명령

```bash
cd /home/linux/jetson-edge-ai-lab
./.venv-vlm/bin/python -B src/vlm/int8_m1_gemmex_check.py
```

실행별 `results/vlm/int8_m1_gemmex_check/run-*/result.json`에 실행 명령, 환경, 조건, cuBLAS 라이브러리 버전, 형상·Stream·정확성 검사 및 오류를 저장한다. 성공 판정은 최상위 `status=COMPLETED`, `int8_cuda_execution_success=true`, 소형·목표 각각의 두 Stream `status=PASS`, 각 Stream의 `stream_match=true`, `stream_synchronized=true`, `buffer_pointers_stable=true`, 모든 `checks.exact_int32_match=true` 및 모든 cuBLAS API 반환 코드 0이다.

### 실제 사전 검증과 한계

- 기존 Python 환경에서 `ctypes`로 실제 cuBLAS 라이브러리 및 함수 심볼을 로딩하고 성공 상태명과 19개 `cublasGemmEx` 인자 규격을 확인했다. 소형·목표 형상에서 CPU INT32 참조를 독립적인 INT64 원소곱·합산과 대조했으며 영벡터, 부호 반전, 경계값, 원래 입력 재호출이 일치했다. 호출을 대체해 기록한 인자로 BLAS layout, 전치, 타입, alpha/beta, Tensor 주소 및 계산 타입 설정을 점검했다. 소형 CPU 대체 실행으로 연속 호출·snapshot 검사 및 Stream 연결 기록 구조를 확인했고, 모의 cuBLAS `CUBLAS_STATUS_NOT_SUPPORTED`(15) 반환 코드의 저장과 예외 전파를 확인했다. 인위적인 한 원소 불일치의 검출, VLM Python 구문, CLI 도움말 검사도 통과했다. 이 사전 검증 시점에는 GPU의 수치·Stream 검증이 남아 있었다.
- Codex 실행 환경에서 신규 명령을 실행했으나 `NvRmMemInitNvmap failed`, `CUDA unknown error`가 발생했다. [실패 JSON](../../../results/vlm/int8_m1_gemmex_check/run-zf8mllrc/result.json)에 `status=FAIL`, `stage=환경 확인`, `cuda_available=false`, `cases={}`와 오류가 기록됐다. 해당 실패 실행에서는 cuBLAS GEMM이 실행되지 않았다.
- 당시 미검증이었던 SM 8.7의 `n=1` 실제 실행, 24개 정수 비교 및 Stream 연속 호출은 아래 일반 SSH 실행으로 확인했다.


### 실제 일반 SSH GPU 실행 결과

[정수 검증 원본 result.json](../../../results/vlm/int8_m1_gemmex_check/run-j9xoqskz/result.json)을 읽어 성공 조건을 대조했다. 실행은 현지 2026-12-20 21:01:45 EST(2026-12-21 02:01:45 UTC)에 시작해 02:01:48 UTC에 종료됐다. `status=COMPLETED`, `stage=완료`, `int8_cuda_execution_success=true`였다. Python 3.10.12, PyTorch 2.8.0(Git `3a67bf9c620e8958a1677e68779be08eb34dafa3`), CUDA 12.6, GPU Orin(SM 8.7), Linux 5.15.148-tegra/aarch64, cuBLAS 12.6.1.4(`cublas_version=120601`)가 기록됐다.

| 형상 | Stream | INT32 정확 일치 | 불일치 원소 | 최대 절대 차이 | Stream 연결·동기화 | 버퍼 주소 유지 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 소형 | default | 6/6 | 0 | 0 | PASS | PASS |
| 소형 | non-default | 6/6 | 0 | 0 | PASS | PASS |
| 목표 | default | 6/6 | 0 | 0 | PASS | PASS |
| 목표 | non-default | 6/6 | 0 | 0 | PASS | PASS |

두 형상과 두 Stream 모두 `original`, `zero`, `negative`, `positive_limit`, `negative_limit`, `original_again` 순서로 제출됐으며 **24/24개 비교(총 24,768개 출력 원소)가 CPU INT32 참조와 정확히 일치**했다. 두 Stream에서 각각 기록된 CPU 참조 및 GPU 출력 최솟값·최댓값도 아래와 같이 일치했다.

| 입력 | 소형 min ~ max | 목표 min ~ max |
| --- | ---: | ---: |
| original | -59,116 ~ 15,798 | -1,454,538 ~ 1,407,956 |
| zero | 0 ~ 0 | 0 ~ 0 |
| negative | -15,798 ~ 59,116 | -1,407,956 ~ 1,454,538 |
| positive_limit | -516,001 ~ 516,001 | -99,096,449 ~ 99,096,449 |
| negative_limit | -516,001 ~ 516,001 | -99,096,449 ~ 99,096,449 |
| original_again | -59,116 ~ 15,798 | -1,454,538 ~ 1,407,956 |

목표 형상의 경계값 99,096,449는 FP32로 정확히 표현할 수 없는 정수이며 INT32 누산 검증 목적을 충족했다. 누산 상한 99,096,576을 넘는 출력은 기록되지 않았다. 모든 Tensor의 장치는 `cuda:0`, 저장소는 연속이고 주소는 4·16바이트 정렬 조건을 충족했다. 기본 Stream의 PyTorch와 cuBLAS 포인터는 모두 0, non-default Stream은 각각 소형 187651191158272, 목표 187651189917552로 두 라이브러리 간 일치했다. 네 실행에서 `stream_synchronized=true`, `buffer_pointers_stable=true`를 확인했다.

| cuBLAS 호출 | 성공 / 전체 |
| --- | ---: |
| cublasCreate_v2, cublasGetVersion_v2, cublasSetPointerMode_v2, cublasDestroy_v2 | 4/4 |
| cublasSetStream_v2 | 4/4 |
| cublasGetStream_v2 | 4/4 |
| cublasGemmEx | 24/24 |
| 합계 | 36/36 |

전 호출에서 반환 코드 0, `CUBLAS_STATUS_SUCCESS`, 메시지 `success`였다. 전체 JSON의 `error_type`, `error`, `synchronization_error`, `first_mismatch` 기록은 없었다. 이에 따라 이 환경의 두 형상에서 패딩 없는 INT8/INT32 `cublasGemmEx` 실행과 결과 정확성 및 순차 Stream 사용 검증을 완료했다. 이 정수 검증 원본에는 타이밍 측정이 없으며, 행렬곱 성능은 아래 후속 벤치마크에서 별도로 비교했다. Tensor Core 사용 여부는 미확인이다.

### 후속 실험. BF16·32행 패딩 INT8·무패딩 INT8 행렬곱 속도 비교

[int8_m1_gemmex_benchmark.py](../../../src/vlm/int8_m1_gemmex_benchmark.py)를 별도 구현했다. 동일한 프로세스에서 06-G와 같은 합성 down_proj 형상(N=2048, K=6144, M=1), CUDA seed 42, 표준정규 BF16 가중치 및 입력, bias 없음 조건을 사용한다. 기존 `quantize_rows`, `pad_input`, cuBLAS ABI 및 GEMM layout을 공유한다. 동일 BF16 가중치와 입력에서 준비한 대칭 INT8 코드([-127, 127])를 두 INT8 경로에 사용한다.

| 경로 | 측정 연산 | 고정 입력·가중치 | 출력 |
| --- | --- | --- | --- |
| `bf16` | `torch.nn.functional.linear` | BF16 [1, 6144], [2048, 6144] | BF16 [1, 2048], 호출마다 할당 |
| `int8_m32` | 기존 `torch._int_mm.out` | 0으로 패딩한 INT8 [32, 6144], 가중치 전치 view [6144, 2048] | INT32 [32, 2048], 고정 버퍼 |
| `int8_m1` | `cublasGemmEx` | INT8 [1, 6144], [2048, 6144] | INT32 [1, 2048], 고정 버퍼 |

두 INT8 경로의 출력 버퍼는 각각 256 KiB, 8 KiB이고 입력은 각각 192 KiB, 6 KiB이다. BF16 Linear의 출력 할당비와 두 INT8 경로의 버퍼 재사용 차이는 호스트 시간에 영향을 줄 수 있다. 동일 입력·가중치 반복, INT8 출력 주소 유지, 기본 Stream의 순차 호출을 전제로 한다. 가중치·입력 양자화, 전치 view, 패딩 Tensor 준비, 출력 버퍼 할당, cuBLAS handle 생성·Stream 설정 및 CUDA Event 준비는 Warm-up 이전에 수행한다. 동적 양자화, 패딩 복사 및 BF16 출력 복원은 측정 범위 밖이다. cuBLAS 호출은 상태 코드를 매번 검사하며 성공 상태의 문자열 조회와 기록은 측정 밖의 검증 호출에서 수행한다.

#### 측정 및 검증 방법

- 경로별 Warm-up 20회, 경로·타이머별 묶음 100회, 총 6라운드로 실행한다. 순서를 순환 및 역전해 세 경로가 각 위치에 두 번씩 나타나도록 한다. 한 경로의 두 타이머 측정 순서도 라운드마다 교대한다.
- 호스트 시간은 묶음 직전에 해당 Stream을 동기화하고 `perf_counter_ns` 측정을 시작해 100회 호출과 종료 Stream 동기화를 포함한다. Python·ctypes·PyTorch 호출, 출력 할당(해당 경로), GPU 작업 완료 대기 비용이 포함된다.
- CUDA Event 시간은 별도 100회 묶음에서 동일 Stream에 시작·종료 Event를 기록하고 종료 Event 동기화 후 경과 시간을 읽는다. Event 시간에는 GPU 작업 사이의 제출 대기가 포함될 수 있다. 두 타이머 각각의 묶음 전체 시간, 호출당 평균, 6라운드 평균들의 중앙값 및 세 쌍의 속도비(BF16/M32, BF16/M1, M32/M1)를 기록한다. 속도비가 1보다 크면 분모 경로의 지연이 더 짧음을 의미한다.
- 측정 전과 후에 별도 검증 호출을 실시한다. INT8 두 경로 첫 행을 동일 CPU INT32 내적과 원소별 비교하고 서로 일치하며 불일치 개수와 최대 절대 차이가 0인지 검사한다. 패딩 입력·출력의 나머지 31행이 0인지 확인한다.
- BF16 출력은 동일 BF16 피연산자의 CPU FP64 내적과 대조해 MAE, RMSE, 최대 절대 오차, relative L2 error 및 유한값 여부를 기록한다. 합성 입력에 대한 실행 확인용 허용 기준으로 `rtol=0.01`, `atol=0.05`를 사용한다(실제 모델 품질 기준은 미설정). 아래 실패 분석에 따라 수정한 벤치마크에서는 초기 BF16 reduction 정책을 측정 밖에서 진단하고, `allow_bf16_reduced_precision_reduction=False` 조건으로 기존 허용 기준을 통과한 BF16 Linear를 측정한다. 세 경로 출력의 유한값, 고정 Tensor 주소 유지, 형상·dtype·장치, Stream 일치를 확인한다. CPU 참조 산출·오차 검사 및 결과 기록은 시간 측정 밖에서 수행한다.

#### 일반 SSH 실행 명령

```bash
cd /home/linux/jetson-edge-ai-lab
./.venv-vlm/bin/python -B src/vlm/int8_m1_gemmex_benchmark.py
```

기존 `.venv-vlm`, PyTorch 2.8.0·CUDA 12.6 빌드 및 시스템 cuBLAS 12.6 계열을 이용하며 추가 의존성은 필요하지 않다. 새 실행마다 `results/vlm/int8_m1_gemmex_benchmark/run-*/result.json`을 생성한다. `verification.before`·`verification.after`의 PASS, `verification.buffer_pointers_stable`, `stream.match`, 최상위 `status=COMPLETED` 및 `int8_cuda_execution_success=true`를 확인한다. `timing_batches`와 `timing_summary.host`, `timing_summary.cuda_event`에서 경로별 실측값을 확인한다.

#### 최초 벤치마크 구현 당시 사전 검증 및 남은 항목

- Python 소스 구문, CLI 도움말 및 기존 PyTorch의 `_int_mm.out` 스키마를 확인했다. 소형 CPU 대체 실행에서 BF16과 INT32 참조 검증, 불일치 검출, 교대 순서 6개의 유일성, 묶음 시간 및 중앙값 계산, cuBLAS 모의 성공·오류 반환 처리 및 handle 정리를 검사했다. CPU 대체 실행은 GPU 시간을 검증하기 위한 측정값으로 사용하지 않았다.
- Codex 환경에서 실행 시 `NvRmMemInitNvmap failed`와 `CUDA unknown error`가 발생해 CUDA 장치 초기화에 실패했다. [실패 원본](../../../results/vlm/int8_m1_gemmex_benchmark/run-ofmmmeso/result.json)은 `status=FAIL`, `stage=환경 확인`, `cuda_available=false`이며 행렬곱 타이밍 값은 없다. 이후 일반 SSH 재실행에서 벤치마크의 정확성 및 실측 시간을 확인했다.
- 기존 06-H 정수 검증 원본의 SHA-256은 `d13e2dd80f86addf9bf616e7b7201dbb0573df38283bb272ecc42eb1281c1230`이다. 기존 소스와 과거 결과를 보존했다.
- 반복 입력의 캐시 효과, 클럭·온도·전력 모드 미제어, 타이밍 경계 및 출력 할당 차이, 라이브러리 내부 알고리즘·workspace·Tensor Core 사용 미확인이 해석상의 한계다. 무패딩 M=1의 전체 W8A8 경로와 실제 모델 적용·정확도·처리량은 미검증 항목이다.


#### 일반 SSH 첫 속도 비교 실패 분석 및 수정 (2026-12-20 현지 시간)

[실패 원본 result.json](../../../results/vlm/int8_m1_gemmex_benchmark/run-mkf28u6b/result.json)을 검토했다. 일반 SSH에서 2026-12-21 02:09:14 UTC(현지 2026-12-20 21:09:14 EST)에 시작해 02:09:16 UTC에 종료됐다. 환경은 Python 3.10.12, PyTorch 2.8.0, CUDA 12.6, Orin SM 8.7, cuBLAS 12.6.1.4이며 `cuda_available=true`, `native_bf16=true`, `allow_bf16_reduced_precision_reduction=true`였다. 최상위 `status=FAIL`, `stage=측정 전 CPU 참조 대조`이며 `timing_batches`와 `timing_summary`가 생성되지 않았다.

| 검증 항목 | 실패 실행 실제 결과 | 불일치 개수 | 최대 절대 차이 |
| --- | --- | ---: | ---: |
| BF16 유한값 | PASS (`all_finite=true`) | 비유한값 0 | — |
| BF16 CPU FP64 원소별 허용 오차 | FAIL (`within_tolerance=false`) | 원본 미기록 | 1.4011952644214034 |
| M=32 INT8 첫 행 CPU INT32 정확 일치 | PASS | 0/2048 | 0 |
| M=1 INT8 CPU INT32 정확 일치 | PASS | 0/2048 | 0 |
| M=32 나머지 31행이 0 | PASS | 0 | 0 |
| 두 INT8 출력 첫 행 일치 | PASS | 0 | 0 |

두 INT8 경로의 CPU 참조와 GPU 출력 범위는 모두 -281747 ~ 276638이었다. BF16 MAE 0.13236101514863075, RMSE 0.18983062161317243, relative L2 error 0.0023678633565214617(약 0.236786%), 기준 L2 norm 3628.0612412831083이 기록됐다. 기존 검증의 `torch.allclose`는 출력별 절대 차이가 `0.05 + 0.01 × |CPU 참조|` 이내인지 확인한다. 원본에는 허용 범위를 초과한 BF16 채널 번호·참조값·출력값이 없어 불일치 개수나 개별 채널의 오차 원인을 추정할 수 없다. 집계 검증을 실패시킨 직접 원인은 BF16의 `within_tolerance=false`이며, INT8 정수 연산과 유한값 확인은 통과했다.

| Tensor | dtype | shape | stride |
| --- | --- | --- | --- |
| BF16 가중치 | BF16 | [2048, 6144] | [6144, 1] |
| BF16 입력 | BF16 | [1, 6144] | [6144, 1] |
| BF16 출력 | BF16 | [1, 2048] | 원본 미기록(연속성 검사 통과) |
| INT8 가중치 | INT8 | [2048, 6144] | [6144, 1] |
| INT8 가중치 전치 view | INT8 | [6144, 2048] | [1, 6144] |
| M=1 INT8 입력 | INT8 | [1, 6144] | [6144, 1] |
| M=32 INT8 입력 | INT8 | [32, 6144] | [6144, 1] |
| M=32 출력 | INT32 | [32, 2048] | [2048, 1] |
| M=1 출력 | INT32 | [1, 2048] | [2048, 1] |

기록된 입력·가중치·INT32 출력은 모두 `cuda:0`에 배치됐고 4바이트 주소 정렬 조건을 만족했다. BF16 출력의 shape·dtype·장치와 연속성은 비교 코드 진입 전 `check_tensor`에서 확인됐으며 stride는 당시 JSON에 저장되지 않았다.

- 24/24개 비교를 통과한 [기존 정수 검증](../../../src/vlm/int8_m1_gemmex_check.py)은 CPU에서 직접 생성한 INT8 균등 난수 및 경계값 입력을 GPU로 복사했다. 이번 벤치마크는 CUDA에서 BF16 난수를 만들고 기존 FP32 대칭 양자화로 INT8 코드를 준비했다. CPU 참조는 두 경로 모두 계산에 사용한 실제 INT8 코드로 산출한다. 이전 정수 검증에는 BF16 Linear 검증이 없었다.
- 두 코드의 직접 호출은 동일한 `Cublas.gemm`, TN layout, INT8/INT32 타입, `alpha=1`, `beta=0`을 사용한다. M=32는 INT8 가중치 전치 view를 사용하고 M=1은 원래 연속 가중치 저장소를 사용한다. 기존 `pad_input`이 나머지 31행을 0으로 초기화하며 실제 실패 결과에서도 패딩 입력·출력 행이 모두 0이었다.
- 소스에서 M=32와 M=1 INT32 출력 버퍼는 개별 할당돼 두 경로가 동일 출력 버퍼를 공유하지 않는다. 기본 Stream에서 두 경로를 제출하고 CPU 대조 전에 `stream.synchronize()`를 호출한다. 실패 원본의 PyTorch·cuBLAS Stream은 모두 0이며 일치했다. `cublasGemmEx`와 handle 생성·버전 조회·pointer mode·Stream 연결·조회·해제까지 7개 API 호출은 반환 코드 0이었다. 이 기록에서는 전치·패딩·출력 덮어쓰기·Stream 오류가 관측되지 않았다. 실제 저장소 주소의 상호 독립성과 주소 유지까지는 당시 JSON에서 별도로 기록하지 않았다.

##### BF16 누산 정책 수정 근거

실패 실행에서 BF16 reduced-precision reduction이 허용돼 있었다. PyTorch 2.8은 일부 GEMM에서 중간 누산을 낮은 정밀도로 줄일 수 있으며, BF16의 해당 옵션을 비활성화하는 정확도 우선 설정을 제공한다. [PyTorch 2.8 Numerical accuracy](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html#reduced-precision-reduction-for-fp16-and-bf16-gemms)

실패 JSON만으로 실제 GPU 커널의 중간 누산 정밀도와 BF16 오차의 세부 발생 위치를 확정할 수 없다. 수정한 벤치마크는 다음과 같이 동일 피연산자·동일 CPU 참조를 사용한 정책 비교를 추가했다.

1. 측정 전에 초기 BF16 정책의 결과를 `bf16_initial_policy_probe`에 기록한다. 유한값, 범위를 초과한 원소 수, 최대 절대 차이, 최초 불일치 채널·참조·출력·허용 범위를 확인한다.
2. PyTorch 프로세스 내부에서 `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`로 설정하고 기존 `rtol=0.01`, `atol=0.05` 및 CPU FP64 비교를 유지한다. 이 상태의 BF16 Linear를 벤치마크하므로 06-G의 기존 reduced-precision 허용 BF16 시간과 직접 동일 조건으로 해석할 수 없다. 종료 시 기존 설정을 복원한다.
3. 각 출력의 dtype·shape·stride·장치, 경로별 비교 결과, `failed_checks`를 기록한다. 새 `preparation_checks`에서 전치 view의 주소와 stride, 고정 Tensor 저장소의 독립성, 패딩 첫 행의 입력 일치 및 나머지 0행을 확인한다. INT32 두 출력은 검증 호출 전에 가능한 누산 범위 밖인 -123456789로 채워 정확한 결과 및 전체 0 패딩 행으로 덮어써졌는지 검사한다.
4. 두 INT8 경로는 기존 CPU INT32 참조와 원소별 정확 일치가 필수이며 허용치는 0이다. BF16 유한값 및 기존 오차 기준, INT32 일치, 패딩, Stream, 측정 전 고정 주소 검사가 모두 통과한 뒤에만 Warm-up과 타이머를 실행한다. 측정 후 동일 검증을 반복한다.

##### 수정 사전 검증 및 재실행

기존 실패 조건(유한 BF16이 허용 범위 초과, 양쪽 INT8은 정확히 일치)을 소형 CPU 대체 실행으로 재현했다. 수정 후 초기 정책에서만 BF16 불일치를 주입해 초기 진단 FAIL, 수정된 정책의 검증 PASS, 이후에만 측정 함수 호출, 6개 교대 순서, handle 해제 및 정책 복원을 확인했다. 두 정책 모두에서 BF16 허용 오차를 위반한 경우와 M=32·M=1 각 경로에 INT32 1 차이를 주입한 경우는 정확한 실패 항목과 불일치 개수·최대 차이를 기록하고 타이머를 실행하지 않았다. 비유한 BF16 출력도 FAIL 및 JSON 저장 가능 상태로 확인했다. Python 구문과 CLI 도움말 검사를 통과했다. CPU 대체 검사는 실제 GPU 정확도 개선을 증명하는 결과로 사용하지 않는다.

수정 당시 Codex 환경에서는 CUDA 초기화가 실패했다. 후속 일반 SSH 재실행으로 BF16 정책 변경 효과와 GPU 타이밍을 아래와 같이 확인했다. 기존 실패 원본 SHA-256은 `b17259748e57b158553087e1c2ccaa720d0cfe4da33aa6b3914d6c445838dda8`으로 대조했다. 기존 24/24 PASS 원본과 정수 검증 코드도 보존했다.

잠재적 해석 변수는 BF16 누산 정책에 따른 커널 선택·속도 차이, 실제 내부 누산 방식 및 반복 입력의 캐시 효과다. 이번 수정의 범위는 세 행렬곱 정확성 검사와 타이밍 진입 조건이며 전체 W8A8 경로 및 전체 모델 적용은 후속에 남긴다.

#### 일반 SSH 재실행 성공 및 원본 검토

[성공 원본 result.json](../../../results/vlm/int8_m1_gemmex_benchmark/run-pznyj8v7/result.json)은 2026-12-21 02:16:25.773594~02:16:29.562062 UTC(현지 2026-12-20 21:16 EST)에 기록됐다. SHA-256은 `bc469de8dede2dcdecf6527df2ca4fd0788a031d69fb33dc4db0cd7bd33ddae4`이다. 원본 명령 및 작업 디렉터리는 위 일반 SSH 명령과 일치한다.

| 항목 | 원본 기록 |
| --- | --- |
| 환경 | Python 3.10.12, Linux 5.15.148-tegra aarch64, PyTorch 2.8.0 (Git `3a67bf9c620e8958a1677e68779be08eb34dafa3`), CUDA 빌드 12.6 |
| GPU | Orin, SM 8.7, `cuda:0`, CUDA 사용 가능, native BF16 지원 |
| cuBLAS | `libcublas.so.12.6.1.4`, API 버전 120601 |
| 입력 | CUDA seed 42, 표준정규 BF16, N=2048, K=6144, M=1, bias 없음 |
| INT8 | FP32 scale 기반 대칭 행별 양자화 [-127, 127], 두 경로 동일 코드 사용 |
| 반복 | 경로별 Warm-up 20회, 타이머별 100회 × 6라운드, 단일 프로세스·기본 Stream, 경로 및 타이머 교대 |
| 정책 | BF16 reduced-precision reduction 비활성화, TunableOp 비활성화, profiler 비활성화 |
| 측정 범위 | 준비된 피연산자의 행렬곱, BF16 호출별 출력 할당, INT8 고정 출력 버퍼 사용 |

최상위 `status=COMPLETED`, `stage=완료`, `int8_cuda_execution_success=true`이다. 기록된 cuBLAS 호출 8/8개(측정 전후 GEMM 2회 포함)는 코드 0으로 성공했다. Warm-up과 측정 호출에서는 매회 반환 코드를 검사하며 성공 문자열 및 개별 호출 기록을 생략한다. PyTorch와 cuBLAS Stream은 모두 0이며 `stream.match=true`이다.

| 검증 항목 | 측정 전 | 측정 후 |
| --- | --- | --- |
| BF16 CPU FP64 비교 (rtol=0.01, atol=0.05) | PASS, 불일치 0/2048 | PASS, 불일치 0/2048 |
| M32 첫 행 CPU INT32 정확 일치 | PASS, 불일치 0/2048, 최대 차이 0 | PASS, 불일치 0/2048, 최대 차이 0 |
| M1 CPU INT32 정확 일치 | PASS, 불일치 0/2048, 최대 차이 0 | PASS, 불일치 0/2048, 최대 차이 0 |
| M32 패딩 입력·출력 31행 | 모두 0 | 모두 0 |
| 두 INT8 결과 첫 행 일치·전체 출력 유한값 | PASS | PASS |
| Stream 동기화·고정 버퍼 주소 유지 | PASS | PASS |
| 집계 검증 | PASS, failed_checks=[] | PASS, failed_checks=[] |

두 INT8 결과 및 CPU 참조의 최솟값·최댓값도 -281747, 276638로 일치했다. 입력·가중치·INT32 출력의 저장소는 전치 view의 공유 저장소를 제외하고 독립적이며 모두 CUDA Tensor, storage offset 0, 주소 mod 4 = 0이다. 전치 view 주소 및 stride, 패딩 첫 행 일치, 준비 단계의 0 패딩 검사가 모두 통과했다. 측정 전후 검증은 INT32 출력에 sentinel -123456789를 채운 다음 실행해 덮어쓰기를 확인했다. 정확성 확인 범위는 고정 합성 입력의 측정 전후 호출이며 매 타이밍 반복의 개별 출력은 검사하지 않았다.

| BF16 정책 | 허용 오차 초과 | MAE | RMSE | 최대 절대 오차 | Relative L2 error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 초기 reduced-precision 허용 (측정 제외) | 52/2048 | 0.13236102 | 0.18983062 | 1.40119526 | 0.00236786 |
| reduced-precision 비활성화 (측정 전·후 동일) | 0/2048 | 0.09013850 | 0.13442682 | 0.69941721 | 0.00167678 |

초기 정책은 모든 값이 유한했으나 허용 오차 검증이 FAIL이었다. 최초 불일치는 채널 44이며 참조 9.461040226742625, 출력 9.625, 허용 절대 차이 0.14461040226742627을 기록했다. 정책 비활성화 후 같은 피연산자와 기준으로 검증을 통과했다. 해당 정책으로 측정한 BF16 결과를 아래에 사용한다. BF16의 실제 내부 누산 방식은 미확인이다.

##### 행렬곱 실측 결과

원본의 36개 묶음(경로 3 × 타이머 2 × 라운드 6)에서 양수·유한한 전체 시간 및 100회로 나눈 호출당 평균을 확인했다. 각 타이머의 6개 묶음 평균으로 중앙값과 속도비를 재계산해 `timing_summary`와 대조했다. 여섯 경로 순열과 타이머 교대도 소스 및 기록과 일치한다.

| 경로 | 호스트 포함 중앙값 (ms/call) | CUDA Event 중앙값 (ms/call) |
| --- | ---: | ---: |
| BF16 | 0.33032222 | 0.3439555168 |
| INT8 M32 | 0.182468215 | 0.1814551973 |
| INT8 M1 | 0.37279644 | 0.3711337662 |

| 속도비 (분자 시간 / 분모 시간) | 호스트 포함 | CUDA Event |
| --- | ---: | ---: |
| BF16 / M32 | 1.8103 | 1.8955 |
| BF16 / M1 | 0.8861 | 0.9268 |
| M32 / M1 | 0.4895 | 0.4889 |

M32는 양쪽 타이머에서 가장 짧았고, M1은 M32보다 각각 약 2.0431배, 2.0453배 오래 걸렸다. 패딩 제거만으로 가속된다고 판단할 근거가 없다. 호출 API와 논리 형상이 함께 달라졌으므로 개별 요인의 인과적 영향은 미확인이다.

| 라운드 | BF16 호스트 / Event (ms) | M32 호스트 / Event (ms) | M1 호스트 / Event (ms) |
| --- | ---: | ---: | ---: |
| 1 | 0.575580 / 0.397081 | 0.208279 / 0.207857 | 0.405989 / 0.404329 |
| 2 | 0.392928 / 0.391895 | 0.208453 / 0.207898 | 0.406006 / 0.404010 |
| 3 | 0.394287 / 0.391841 | 0.208240 / 0.207831 | 0.405317 / 0.404930 |
| 4 | 0.267314 / 0.296070 | 0.155123 / 0.155079 | 0.339616 / 0.338193 |
| 5 | 0.267716 / 0.265574 | 0.155277 / 0.155020 | 0.340276 / 0.338122 |
| 6 | 0.267256 / 0.265589 | 0.156696 / 0.154836 | 0.340161 / 0.338258 |

4라운드부터 세 경로의 시간이 함께 낮아졌다. 모든 라운드에서 M1이 M32보다 길었다. 원본에는 전력 모드·클럭·온도 관측값이 없어 변화의 원인을 확정할 수 없다. 호스트 시간과 CUDA Event 시간은 각각 다른 100회 실행에서 얻었으며 Event 사이의 GPU 유휴·제출 대기가 포함될 수 있다. 두 값의 차이로 호스트 비용을 분리하거나 CUDA Event를 단일 커널의 실행 시간으로 간주할 수 없다. 양자화·패딩 준비·복원 및 실제 모델 적용 결과는 이 측정 범위 밖이다.

#### 두 INT8 실행 경로 차이 조사

[M1 INT8 실행 경로 조사](m1-int8-research.md#06-h-int8-실행-경로-조사-및-명령-준비)에 API·전치·layout·알고리즘 설정 비교를 기록했다. 이후 사용자가 관리자 권한으로 수집한 기존 Nsight Compute 보고서 두 개를 읽어 아래 결과를 확인했다. [수집 원본](../../../results/vlm/int8_m1_gemmex_profile/run-21GGam2h/) · [전체 커널명·수집 환경·지표 분석](m1-int8-research.md#06-h-nsight-compute-실제-실행-경로-분석)

| 경로 | 커널 (축약 표시) | Grid | Block | GPU 실행 시간 (µs) |
| --- | --- | --- | --- | ---: |
| M32 | `Kernel2<cutlass_80_tensorop_i16832gemm_s8_64x64_64x6_tn_align16>` | (8, 4, 1) | (128, 1, 1) | 521.280 |
| M1 | `gemmSN_kernel_int32<...>` | (256, 1, 1) | (256, 1, 1) | 879.488 |

각 경로의 Warm-up 이후 단일 호출에서 커널 1개를 수집했다. `gpu__time_duration.sum`의 M1/M32 비는 1.68717배이며 일반 벤치마크의 약 2.04배 시간비와 별개의 진단 수치다. M32의 cuBLASLt 경로와 M1의 `cublasGemmEx` 경로는 서로 다른 커널 구현을 실행했다. M1의 launch block 수는 8배이고 Waves Per SM은 8로 M32의 1.33보다 크다. 이러한 실행 구성과 메모리·연산 경로의 차이가 지연에 영향을 줄 가능성이 있으나 실제 병목의 원인과 기여도는 미확인이다. 실행된 INT8 Tensor Core 명령·연산 수를 나타내는 수집 지표가 없어 두 경로의 Tensor Core 사용 여부는 미확인이다.

- **검증 완료** — 원본 벤치마크 JSON의 정확성·측정 조건·36개 묶음 평균·중앙값·속도비 대조, Nsight Compute 두 보고서의 전체 커널명·launch 구성·GPU 시간과 정확성 metadata 확인 및 원본 보존.
- **미확인** — 런타임 알고리즘 ID·workspace, 라이브러리 내부 처리와 실제 Tensor Core·`dp4a` 명령 실행, 상세 병목, 전체 W8A8 지연과 실제 모델 성능. 추가 프로파일링 수집은 수행하지 않았다.
- **잠재적 위험** — 클럭·온도·전력 상태와 캐시 변동, 서로 다른 API 및 형상으로 인한 실행 특성 차이, 프로파일러 계측에 따른 단일 커널 진단 시간의 변동.

### INT8 탐색 완료 및 Lab 06 정리

06-G와 06-H의 탐색을 완료했다. 06-G의 버퍼 재사용 W8A8 전체 경로는 같은 실행의 BF16보다 느렸으며, 06-H의 준비된 무패딩 INT8 행렬곱도 같은 실행의 BF16 및 M32보다 느렸다. 현재 구현의 전체 모델 적용은 보류했다. 06-H의 프로파일링은 별도 단일 호출의 진단값이며 일반 벤치마크와 구분한다.

결론의 적용 범위는 Jetson Orin, 기존 PyTorch·CUDA·cuBLAS 환경의 고정 합성 `down_proj` 형상, 양자화 및 행렬곱 구현과 측정 조건이다. 다른 INT8 구현의 성능과 모델의 추가 최적화 가능성은 미확인이다. 후속 06-I에서는 BF16·INT4 256 및 BF16 128·64의 GPU 비교 실행·결과 분석을 완료했다. 사람 정답 확정·채점과 구성별 통제된 반복 측정은 미수행이다. [실측 결과 및 한계](quality-baseline.md)

**Lab 06 마무리 상태 · 진행 중 — 현재 탐색 종료, 후속 실험 보류** (2026-12-21). 딥엑스 준비를 위해 현재까지의 실험 기록을 정리했다. FP16, 정량 품질 평가, 추가 Vision Token Compression 구현, KV Cache 길이별 분석, TensorRT 및 다른 INT8 경로 검증은 보류했다.

[Lab 목차](../README.md)
