# Lab 06. VLM Optimization

**상태 · Planned**

[Lab 05](../lab-05-vlm-deployment/README.md)에서 정할 VLM 기준선에 최적화를 적용하고, Jetson Orin Nano Super에서 메모리·지연 시간·답변 품질의 변화를 비교할 계획이다. 적용 범위는 선정 모델과 Runtime의 연산 지원을 확인한 뒤 결정한다.

| Sub Lab | 기술 | 실험 계획 |
| --- | --- | --- |
| 06-A | FP16 | 지원되는 구간의 Half Precision Inference와 메모리·지연 시간 변화 확인 |
| 06-B | INT8 / INT4 | 가중치 및 활성화의 정밀도 설정별 Quantization 적용 가능성과 품질 변화 비교 |
| 06-C | Vision Token Compression | Vision Token 수를 줄였을 때 Prefill 비용과 이미지 질의응답 품질 비교 |
| 06-D | KV Cache | 컨텍스트·생성 길이가 증가할 때 Cache의 메모리 사용량과 Decode 속도 분석 |
| 06-E | TensorRT | Vision Encoder 또는 LLM 서브그래프의 변환 가능성과 엔진 실행 범위 확인 |
| 06-F | Comparative Benchmark | 같은 이미지, 질문, 생성 조건에서 기준선과 최적화 구성을 반복 측정 |

## π₀.₅ Lightweighting 경험과 연결

이전 π₀.₅ Lightweighting 프로젝트의 W8A8 / INT8 Quantization, Structured FFN Pruning, Vision Token Compression, Vision Feature 분석 경험을 실험 설계에 참고한다. W8A8은 가중치와 활성화에 모두 8비트 정밀도를 적용하는 구성이며, VLM에서 이를 사용할 수 있는지는 연산과 Runtime 지원에 따라 확인한다. Structured FFN Pruning과 Vision Feature 분석은 이전 프로젝트의 경험이다. 표의 항목은 이 저장소의 향후 VLM 실험이다.

동일한 데이터와 생성 조건으로 TTFT, Tokens/sec, RAM과 답변 품질을 비교할 계획이다. 최적화 구성을 한 번에 하나씩 바꿔 효과를 확인하고, 실행 중 자원 관측과 Runtime 로그를 근거로 병목 변화를 해석한다. 적용 결과와 성능 수치는 실험 후 기록한다.

## Lab 06-F. BF16과 전체 down_proj INT4 성능 비교

**상태 · 측정 준비 (GPU 실측 예정)**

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

`./.venv-vlm/bin/python -I -B -S`의 `compile()`로 VLM Python 파일 8개의 구문을 검사했다. 기존 Streamer·시간 계산·자원 수집·요청 측정 및 집계 함수의 AST 일치, 기존 및 신규 CLI 인자 전달, 잘못된 구성·진단 중복·반복 횟수 거부, INT4 대상 28개와 모듈 import를 표준 라이브러리로 확인했다. 도움말 및 `git diff --check`도 통과했다. PyTorch 모델 로딩, CUDA 실행 및 신규 벤치마크 결과 생성은 미수행이다.

### 결과 분석 기준 및 한계

실측 후 두 원본의 모델, 이미지 해시, 버전, 생성 조건과 측정 성공 횟수를 대조한다. 신규 토큰 수와 EOS 여부 및 생성 ID·응답을 요청별로 비교하고 차이가 있으면 기록한다. 생성 길이가 다르면 전체 요청 시간과 함께 Decode Tokens/sec 및 TTFT를 검토한다. 요청 시간 감소만으로 연산 가속을 확정할 수 없으며 단일 이미지 답변으로 품질 보존이나 내부 하드웨어 병목 원인을 판단할 수 없다. 교체 중 임시 Tensor로 인한 peak, 공유 RAM 부족과 Swap, Allocator 캐시 및 표본 사이의 자원 변화가 잠재적 위험이다. 실제 성능과 메모리 수치, 종료 조건 및 GPU 실행은 후속 측정에서 확인한다.

[Lab 목차](../README.md)
