# Lab 06. VLM Optimization

**상태 · In Progress (06-F 측정·분석 완료)**

[Lab 05](../lab-05-vlm-deployment/README.md)의 VLM 기준선에 최적화를 적용하고, Jetson Orin Nano Super에서 메모리·지연 시간·답변 품질의 변화를 비교한다. 적용 범위는 선정 모델과 Runtime의 연산 지원에 따라 결정한다.

| Sub Lab | 기술 | 실험 계획 |
| --- | --- | --- |
| 06-A | FP16 | 지원되는 구간의 Half Precision Inference와 메모리·지연 시간 변화 확인 |
| 06-B | INT8 / INT4 | 가중치 및 활성화의 정밀도 설정별 Quantization 적용 가능성과 품질 변화 비교 |
| 06-C | Vision Token Compression | Vision Token 수를 줄였을 때 Prefill 비용과 이미지 질의응답 품질 비교 |
| 06-D | KV Cache | 컨텍스트·생성 길이가 증가할 때 Cache의 메모리 사용량과 Decode 속도 분석 |
| 06-E | TensorRT | Vision Encoder 또는 LLM 서브그래프의 변환 가능성과 엔진 실행 범위 확인 |
| 06-F | Comparative Benchmark | 같은 이미지, 질문, 생성 조건에서 기준선과 최적화 구성을 반복 측정 |

06-F의 전체 `down_proj` INT4 비교 측정과 분석을 완료했다. 06-B의 INT4 가중치 적용 가능성은 해당 28개 Linear에서 확인했다. 기존 계획의 FP16, INT8 및 활성값 양자화, 정량적 답변 품질 비교, Vision Token Compression, KV Cache 길이별 분석, TensorRT 변환·실행 검증은 완료 여부가 확인되지 않았다. 따라서 Lab 06 전체는 진행 중이다.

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

[Lab 목차](../README.md)
