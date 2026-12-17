# Lab 04-C: YOLO26n PyTorch CPU/GPU 반복 추론 벤치마크

## 실험 목적과 현재 상태

[benchmark.py](../src/yolo/benchmark.py)는 한 장의 이미지를 메모리에 읽고 동일한 모델 인스턴스로 반복 추론하여 지연 시간 분포를 측정한다. CPU와 GPU를 별도 프로세스로 실행해 같은 조건의 통계를 비교한다. **코드 구현 및 비추론 검사를 완료했으며 실제 CPU/GPU 벤치마크는 미검증이다. 이 문서에는 실제 성능 결과를 기록하지 않는다.**

현재 실험은 단일 이미지 반복 추론 성능 측정이다. 전체 영상 파이프라인, 카메라·디코더·출력 처리량, 데이터셋 기반 정확도 평가가 아니다. tegrastats와 GPU 사용률·RAM·온도·소비전력 모니터링은 별도 단계에서 추가한다.

## 실험 환경과 통제 변수

기존 Lab 04-A/B의 기준 환경은 Jetson Orin Nano Super 8GB, JetPack 6.2.1, CUDA 12.6, Python 3.10.12, PyTorch 2.8.0, Torchvision 0.23.0, Ultralytics 8.4.244, OpenCV Headless 4.11.0.86이다. 이번에는 환경을 변경하거나 패키지·모델을 다운로드하지 않았다. 실제 실행 환경의 패키지 버전, OS·아키텍처, PyTorch CUDA 버전, GPU 실행 시 GPU 이름, PyTorch 스레드 수와 TF32/cuDNN 설정은 JSON에 기록한다. FP32 Tensor 설정 자체가 TF32 사용 금지를 의미하지 않으므로 해당 플래그도 비교한다.

| 조건 | 기본값 |
| --- | --- |
| 모델 / 입력 | `models/yolo26n.pt` / `.cache/samples/bus.jpg` |
| 장치 | `--device 0` 또는 `--device cpu` (기본값 `0`) |
| 정밀도 / 배치 | FP32 (`quantize=32`, 원본 모델 `float()`), `batch=1` |
| 입력 크기 / 패딩 | `imgsz=640`, `rect=False` |
| Confidence | `conf=0.25` |
| 최초 호출 | 1회, 별도 시간 기록 |
| 추가 Warm-up / 통계용 반복 | 10회 / 100회 |

비교 시 모델·이미지·패키지·정밀도·입력 크기·Confidence·배치·Warm-up·반복 횟수를 동일하게 유지한다. 다른 작업의 부하, 실행 순서, 전력 모드, 클럭, 온도에 따라 분포가 달라질 수 있다. 이 코드는 시스템 설정을 변경하지 않으며 전력·클럭·온도를 자동 수집하지 않는다. 사용자가 해당 조건과 실행 시각을 별도 기록해야 한다. 반복 중 같은 입력을 사용하므로 입력 다양성이 있는 서비스의 성능을 대표하지 않는다.

## 배경 지식

### rect=False와 기존 Smoke Test의 차이

`rect=False`는 정사각형 목표 크기로 패딩하여 CPU/GPU의 입력 계산량을 맞추려는 설정이다. 설치된 Predictor는 stride에 맞게 `imgsz`를 보정하므로 사용자 지정 크기가 그대로 적용된다고 가정하지 않는다. 기존 Smoke Test는 `rect=True`였고 실제 CLI 입력은 `(1, 3, 640, 480)`이었다. 이번 기본 설정은 정사각형 입력을 의도하지만, **실측 Shape는 실행 시 관찰하여 기록하며 `(1, 3, 640, 640)`으로 하드코딩하지 않는다.** 계산량이 다르므로 Lab 04-B의 단일 실행 수치와 직접 Speedup을 계산하지 않는다.

설치된 `engine/model.py`의 `add_callback`, `engine/predictor.py`의 `on_predict_start`와 `inference`, `nn/autobackend.py`의 `AutoBackend(nn.Module).forward`를 읽어 지원 경로를 확인했다. 최초 `on_predict_start`에서 PyTorch `register_forward_pre_hook`을 등록해 실제 AutoBackend 입력의 BCHW Shape·dtype·장치를 읽는다. 관찰 직후 hook을 제거하며, 최초 호출 종료 시 콜백도 제거한다. 반복 측정에는 관찰 hook이 없다. 최초 호출 시간에는 관찰 비용이 포함된다. 호환되지 않는 버전에서는 검증 실패로 종료할 수 있으며 추정 Shape로 대체하지 않는다. 이 Shape는 최초 실제 추론 입력의 관측값이며 모든 반복을 별도로 관찰한 값은 아니다.

### 최초 실행과 추가 Warm-up

이미지 디코딩을 마친 뒤 `YOLO(...)` 생성 시간을 별도로 측정한다. 원본 모델의 FP32 변환 시간도 따로 기록한다. 최초 `predict`에는 Predictor 생성, 모델 복제·장치 준비, fusion, 내부 Warm-up 등 초기 비용이 포함될 수 있다. 이후 사용자가 지정한 추가 Warm-up을 수행하고 통계용 반복을 시작한다. `--warmup 0`도 최초 호출을 생략하지 않는다. 추가 Warm-up은 안정 상태에 접근하기 위한 준비이며 안정화 자체를 보장하지 않는다.

### CUDA 비동기 실행과 Synchronization

CUDA 작업은 Python 호출 반환 시 완료되지 않을 수 있다. GPU 측정은 `torch.cuda.synchronize(요청 장치)` → `time.perf_counter()` → `predict()` → 같은 장치 동기화 → 종료 시각 순서다. 시작 전 동기화는 측정 밖, 종료 동기화는 측정 안에 있다. 최초 호출도 같은 방식이며, 첫 시작 전 동기화에서 발생할 수 있는 CUDA 컨텍스트 초기화는 최초 predict 시간에서 제외된다. 모델 생성 시간은 CPU 체크포인트 로드 구간을 측정한다.

CPU 경로에서는 이 프로그램이 CUDA 동기화를 호출하지 않는다. GPU 실패 시 CPU로 재시도하지 않으며 최초 호출 후 `model.predictor.device`와 실제 입력 Tensor 장치가 요청과 일치하는지 확인한다. 원본 `model.device`는 추론용 복제 모델과 다를 수 있어 사용하지 않는다.

### Wall-clock Latency와 Results.speed

`wall_clock_ms`는 메모리 이미지에 대한 `predict` 전체 호출과 GPU 종료 동기화 시간이다. 매 호출의 Python/API 처리, 입력 준비, 전처리·추론·후처리, 결과 생성 등의 비용이 포함될 수 있다. `Results.speed`는 Ultralytics가 내부 구간에서 측정한 이미지당 전처리·추론·후처리 시간(ms)이다. 설치된 `ops.Profile`은 CUDA 구간에서도 동기화를 사용하므로 이 벤치마크는 해당 프로파일링 비용이 있는 API 경로를 측정한다.

세 단계의 합은 `stages_total_ms`이며 전체 Wall-clock과 같다고 가정하지 않는다. 이미지 파일 읽기·디코딩, 모델 생성·FP32 변환, 최초 predict, 추가 Warm-up, 결과 객체 수 접근, 통계·CSV·JSON 저장은 반복 Wall-clock에서 제외한다. Bounding Box 이미지·탐지 JSON을 반복 중 저장하지 않고 `verbose=False`로 호출한다. 영상 End-to-End 지연 시간을 측정한 것이 아니다.

### 통계와 비교 수식

모든 지연 시간 지표에 같은 정의를 적용한다. 최초 호출과 추가 Warm-up은 표본에서 제외한다.

- Mean: `sum(x) / N`.
- Median: 정렬한 가운데 값, 짝수이면 가운데 두 값의 평균.
- Std: 모집단 표준편차 `sqrt(sum((x - Mean)^2) / N)`. 표본 표준편차의 `N-1`을 사용하지 않는다. N=1이면 0이다.
- P95: 오름차순 정렬 후 0 기반 위치 `r=(N-1)*0.95`에서 아래·위 값 사이를 선형 보간한다. N=1이면 유일한 값이다.
- Min / Max: 최솟값 / 최댓값.
- FPS 환산: `1000 / Mean_latency_ms`. 각 지표별 평균으로 계산하며 개별 FPS의 평균이 아니다. 평균이 0이면 JSON `null`이다. `inference_ms` 기준은 추론 구간만, `wall_clock_ms` 기준은 메모리 predict 호출 기준이다. 실제 영상 스트리밍 FPS가 아니다.
- Speedup: 동일 지표의 `CPU Mean / GPU Mean`. 예를 들어 전체 predict 비교에는 양쪽 `wall_clock_ms.mean`을 사용한다. 서로 다른 구간의 평균을 섞지 않는다. 코드는 한 장치의 통계만 저장하며 Speedup은 두 실행 결과로 계산한다.

## 구현과 실행 방법

기존 [inference.py](../src/yolo/inference.py)는 수정하지 않는다. 그 파일의 프로젝트 루트 기준 경로 함수를 재사용하고, 로컬 파일 검증·캐시 환경변수·실제 Predictor 장치 확인 방식을 따른다. Python 표준 라이브러리와 기존 설치 패키지만 사용한다. `--help`와 인자 검증은 Ultralytics/PyTorch import 전에 처리한다.

상대 경로는 현재 디렉터리와 무관하게 프로젝트 루트 기준이다. `~` 및 절대 경로를 지원한다. 모델·이미지가 없거나 모델이 `.pt`가 아니면 다운로드 없이 종료한다. 출력은 프로젝트 내부로 제한하며 심볼릭 링크는 정규화한다. 결과 파일의 심볼릭 링크, 입력과 같은 파일 및 입력의 하드 링크 덮어쓰기를 거부한다. 설정·임시·모델 캐시도 `.cache/` 아래로 지정하고 자동 설치·온라인 확인과 CUDA 디스크 캐시를 끈다.

다음 명령은 **사용자가 일반 SSH 터미널에서 실행할 실제 검증 명령**이다. Codex 샌드박스에서는 실제 CPU/GPU 반복 추론을 실행하지 않았다. 기존 `.venv`를 사용하며 설치 명령은 없다.

```bash
cd /home/linux/jetson-edge-ai-lab
.venv/bin/python -B src/yolo/benchmark.py --help

# CPU
.venv/bin/python -B src/yolo/benchmark.py \
  --model models/yolo26n.pt --source .cache/samples/bus.jpg \
  --device cpu --imgsz 640 --conf 0.25 --warmup 10 --iterations 100 \
  --output .cache/benchmarks/yolo26n_cpu

# GPU 0: 동일 조건의 별도 프로세스
.venv/bin/python -B src/yolo/benchmark.py \
  --model models/yolo26n.pt --source .cache/samples/bus.jpg \
  --device 0 --imgsz 640 --conf 0.25 --warmup 10 --iterations 100 \
  --output .cache/benchmarks/yolo26n_gpu

# 두 결과의 설정·실제 장치·최초 입력 Shape·통계 확인
.venv/bin/python -B -m json.tool .cache/benchmarks/yolo26n_cpu/summary.json
.venv/bin/python -B -m json.tool .cache/benchmarks/yolo26n_gpu/summary.json
wc -l .cache/benchmarks/yolo26n_{cpu,gpu}/measurements.csv

git check-ignore .cache/benchmarks/yolo26n_cpu/measurements.csv \
  .cache/benchmarks/yolo26n_gpu/summary.json
git diff --check
```

기본 반복이면 CSV는 헤더를 포함해 101행이어야 한다. JSON의 실제 장치는 CPU `cpu`, GPU `cuda:0`, 입력 dtype은 `torch.float32`인지 확인한다. CPU/GPU 입력 Shape와 공통 설정이 같은지 대조한다. 실제 가속 여부를 판단할 때 요청 인자만 보지 말고 Predictor·Tensor 장치를 함께 확인한다.

## 출력 데이터 구조와 덮어쓰기

`--output` 생략 시 CPU는 `.cache/benchmarks/yolo26n_cpu/`, GPU는 `.cache/benchmarks/yolo26n_gpu/`다. GPU 번호별로 경로가 나뉘지 않는다. 같은 디렉터리로 실행하면 `measurements.csv`와 `summary.json`을 **덮어쓴다**. 실행 이력을 보존하려면 고유한 `--output`을 사용한다. 두 파일을 순차 저장하므로 오류나 중단 시 일부 파일만 갱신될 수 있다. 생성 결과는 `.gitignore`의 `.cache/` 규칙으로 제외한다.

| CSV 열 | 의미 |
| --- | --- |
| `iteration` | 1부터 시작하는 통계용 반복 번호 |
| `preprocess_ms`, `inference_ms`, `postprocess_ms` | `Results.speed` 단계별 시간 |
| `stages_total_ms` | 세 단계 시간의 합 |
| `wall_clock_ms` | predict 전체 Wall-clock |
| `detections` | 결과 Bounding Box 수 |

| JSON 키 | 내용 |
| --- | --- |
| `started_at_utc`, `command` | 이미지 로딩 직전 UTC 시각 및 Python 실행 경로·인자 |
| `environment` | 실제 패키지·플랫폼·CUDA 빌드 버전, GPU 이름 또는 null, 스레드·TF32 설정, 자원 조건 미측정 표시 |
| `settings` | 절대 입력·출력 경로, 요청·실제 장치, FP32·배치·패딩·반복 설정, 원본 HWC, 최초 실제 입력 Shape·dtype·장치 |
| `startup_ms` | `model_creation`, `fp32_conversion`, `first_predict` |
| `statistics_ms` | 다섯 지연 지표별 `mean`, `median`, `std`, `p95`, `min`, `max`, `fps_from_mean` (FPS만 초당 환산 단위) |
| `definitions`, `timing_scope` | 계산식, 측정 경계 및 제외 항목 |

## 검증 결과와 트러블슈팅

이번 구현 단계에서는 Python 문법, `--help`, 가상 데이터의 통계 계산, 인자 유효성, 프로젝트 루트 기준 경로와 출력 제한, 대역 predict의 CPU/GPU 동기화 순서 및 저장 구조, `git diff --check`, 출력 경로의 Git 제외 여부를 검사했다. 실제 모델을 로드하거나 CPU/GPU 추론을 실행하지 않았다. 비추론 검사는 실제 Ultralytics 실행 성공이나 성능을 입증하지 않는다.

검사에는 기존 `.venv/bin/python -B`와 표준 라이브러리만 사용했다. 가상 데이터 `[1, 2, 3, 4, 5]`에서 Mean=3, Median=3, 모집단 Std=√2, P95=4.8, Min=1, Max=5를 확인했다. N=1, 평균 0, 비어 있는 입력·음수·NaN·무한대도 검사했다. 경로 검사는 다른 작업 디렉터리, 절대 경로·`~`·`..`, 프로젝트 외부 출력, 심볼릭 링크·하드 링크를 포함한다. 대역 실행의 가짜 Shape와 시간은 실제 벤치마크 결과로 사용하지 않는다.

이번 로컬 검사 스크립트와 실행 기록은 Git 제외 경로 `.cache/benchmark_checks/`에 보관한다. 실행한 주요 명령은 다음과 같다. 검사 스크립트는 로컬 보조 파일로 Git에 포함하지 않는다.

```bash
.venv/bin/python -B .cache/benchmark_checks/verify.py
.venv/bin/python -B src/yolo/benchmark.py --help
git diff --check
git check-ignore .cache/benchmarks/yolo26n_cpu/measurements.csv \
  .cache/benchmarks/yolo26n_cpu/summary.json \
  .cache/benchmarks/yolo26n_gpu/measurements.csv \
  .cache/benchmarks/yolo26n_gpu/summary.json
```

- 장치 불일치나 입력 FP32 검증 실패: 결과 저장 전에 종료한다. 요청 장치·설치 버전·일반 SSH 접근을 점검한다.
- 이미지 디코딩 실패: 기존 로컬 이미지의 형식과 내용을 확인한다. 자동 샘플 다운로드를 수행하지 않는다.
- 샌드박스 CUDA 오류: 기존 정상 환경을 재설치하지 말고 일반 SSH 터미널에서 실행한다.
- 출력 권한·저장 공간 오류: 프로젝트 내부의 다른 출력 경로를 사용하고 두 파일이 같은 실행에서 나온 것인지 확인한다.

## 한계 및 참고 자료

실제 GPU 접근, 반복 추론 완료, 장치·Shape 관찰 hook의 런타임 동작, 실측 CSV/JSON, CPU/GPU 성능 차이는 아직 검증하지 않았다. 메모리·온도·전력·GPU 사용률을 수집하지 않는다. 백그라운드 부하와 열 상태를 통제하지 않으면 성능 비교가 달라질 수 있다. 임의의 객체 탐지 체크포인트나 다른 Ultralytics 버전의 호환성은 보장하지 않는다. 모델 파일의 해시와 전체 시스템 의존성 Lockfile은 수집하지 않는다.

- [기존 단일 이미지 추론 기록](yolo_inference.md)
- [PyTorch 및 YOLO 환경 구성](pytorch_yolo_setup.md)
- [개발 규칙](../AGENTS.md)
- 로컬 API 확인: `.venv/lib/python3.10/site-packages/ultralytics/engine/model.py`, `engine/predictor.py`, `engine/results.py`, `nn/autobackend.py`, `utils/ops.py`
