# Lab 04-C: YOLO26n PyTorch CPU/GPU 반복 추론 벤치마크

**상태 · Completed**

## 실험 목적과 현재 상태

[benchmark.py](../src/yolo/benchmark.py)는 한 장의 이미지를 메모리에 읽고 프로세스마다 모델 인스턴스 하나를 재사용해 지연 시간 분포를 측정한다. CPU와 GPU를 별도 프로세스로 실행해 장치와 연산 정책에 따른 차이를 확인했다. Jetson에서 조건별 100회 반복 측정 3건을 완료했으며, 별도 GPU 실험에서 정책별 Raw Output의 수치 오차를 비교했다. 이후 GPU IEEE FP32 1,000회 반복과 `tegrastats` 자원 관측, 두 GPU 정책의 최종 Detection 비교를 추가했다. 별도의 Nsight Compute 커널 추적으로 정책별 실제 TF32 연산을 확인했으며, 정답 기반 COCO 500장 정확도 평가는 [Lab 04-D](yolo_precision_evaluation.md)에 기록했다. 아래 결과는 2026-12-17~18 UTC에 저장된 실험 기록을 읽어 대조했다.

## 실험 환경과 통제 변수

기준 환경은 Jetson Orin Nano Super 8GB, JetPack 6.2.1, CUDA 12.6, Python 3.10.12, PyTorch 2.8.0, Torchvision 0.23.0, NumPy 1.26.4, Ultralytics 8.4.244, OpenCV Headless 4.11.0.86이다. OS·패키지 구성 방법은 [Lab 04-A](pytorch_inference.md)에 정리했다. 세 실행의 JSON에서 공통 패키지 버전과 `aarch64`, GPU 실행의 `gpu_name=Orin`을 확인했다.

| 조건 | 공통 설정 및 실측값 |
| --- | --- |
| 모델 / 입력 | `models/yolo26n.pt` / `.cache/samples/bus.jpg` |
| 정밀도 / 배치 | FP32 (`quantize=32`, 원본 모델 `float()`), `batch=1` |
| 입력 크기 / 패딩 | `imgsz=640`, `rect=False`. 최초 실제 입력 `(1, 3, 640, 640)` (BCHW) |
| Confidence | `conf=0.25` |
| 최초 호출 | 1회, 별도 시간 기록 |
| 추가 Warm-up / 통계용 반복 | 10회 / 100회 |
| Intra-op / Inter-op | 5 / 6 |
| `cudnn_benchmark` | `False` |

| 실험 | 실제 장치 | Precision Policy |
| --- | --- | --- |
| A | CPU (`cpu`) | IEEE FP32 |
| B | GPU (`cuda:0`) | IEEE FP32 |
| C | GPU (`cuda:0`) | FP32 + cuDNN Convolution TF32 허용 |

A와 B는 같은 IEEE FP32 정책에서 장치에 따른 차이를 비교한다. B와 C는 GPU에서 cuDNN Convolution 정책만 바꿔 비교한다. 프로세스별 `started_at_utc`에 기록된 실행 순서는 A(12:02), B(12:05), C(12:07)다.

## 배경 지식

### rect=False와 기존 Smoke Test의 차이

`rect=False`는 정사각형 목표 크기로 패딩하여 CPU/GPU의 입력 계산량을 맞추는 설정이다. 설치된 Predictor는 stride에 맞게 `imgsz`를 보정하므로 실행 시 실제 Tensor를 관찰한다. 기존 `rect=True` Smoke Test에서 관측된 CLI 입력은 `(1, 3, 640, 480)`이었으며 이번 반복 측정은 세 실행 모두 `(1, 3, 640, 640)`이었다. 장치 간 Speedup은 입력 크기와 조건을 맞춘 반복 측정값으로 계산한다.

설치된 `engine/model.py`의 `add_callback`, `engine/predictor.py`의 `on_predict_start`와 `inference`, `nn/autobackend.py`의 `AutoBackend(nn.Module).forward`를 읽어 지원 경로를 확인했다. 최초 `on_predict_start`에서 PyTorch `register_forward_pre_hook`을 등록해 실제 AutoBackend 입력의 BCHW Shape·dtype·장치를 읽는다. 관찰 직후 hook을 제거하며, 최초 호출 종료 시 콜백도 제거한다. 반복 측정에는 관찰 hook이 없다. 최초 호출 시간에는 관찰 비용이 포함된다. 호환되지 않는 버전에서는 검증 실패로 종료할 수 있으며 추정 Shape로 대체하지 않는다. 이 Shape는 최초 실제 추론 입력의 관측값이며 모든 반복을 별도로 관찰한 값은 아니다.

### FP32 Precision Policy

FP32는 Tensor를 저장하는 dtype이고 `fp32_precision`은 지원되는 Backend가 FP32 입력을 내부에서 계산할 때 적용하는 정책이다. TF32는 지원되는 연산의 입력을 더 낮은 유효 정밀도로 반올림하고 FP32로 누적할 수 있다. 이번 비교에서는 Tensor dtype을 FP32로 유지하면서 GPU의 cuDNN Convolution에만 TF32를 허용했다. [PyTorch CUDA의 TF32 설명](https://docs.pytorch.org/docs/main/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

| `torch.backends` 기준 속성 | A·B (`ieee`) | C (`cudnn-conv-tf32`) |
| --- | --- | --- |
| `fp32_precision` (Global) | `ieee` | `ieee` |
| `cuda.matmul.fp32_precision` | `ieee` | `ieee` |
| `cudnn.fp32_precision` | `ieee` | `ieee` |
| `cudnn.conv.fp32_precision` | `ieee` | `tf32` |
| `cudnn.rnn.fp32_precision` | `ieee` | `ieee` |

Jetson용 PyTorch 2.8.0 빌드에서 위 API를 사용했다. 통제 벤치마크는 기존 `allow_tf32` 접근을 제거했고 CPU에는 `ieee`만 허용한다. 설정 후 Getter를 확인하고 불일치 시 종료한다. 최종 Getter 값은 `environment.fp32_precision_settings`에 저장한다.

### PyTorch Thread Control

Intra-op은 개별 연산 내부의 CPU 병렬 처리에, Inter-op은 연산 간 병렬 작업에 관여한다. Inter-op은 프로세스 시작 시 병렬 연산 전에 한 번 설정한다. 설치된 Ultralytics 8.4.244의 `select_device()`는 CPU 경로에서 `torch.set_num_threads()`를 호출할 수 있다. 최초 `on_predict_start` 콜백은 장치 선택 이후이자 내부 Warm-up 이전에 실행되므로 이때 Intra-op을 5로 복원한다. `torch.get_num_threads()`와 `torch.get_num_interop_threads()`로 실제 값을 확인한다. [PyTorch CPU 스레드 설정](https://docs.pytorch.org/docs/2.8/notes/cpu_threading_torchscript_inference.html#runtime-api)

`OMP_NUM_THREADS`는 OpenMP 환경변수다. 현재 Ultralytics는 값이 비어 있으면 `1`을 지정한다. PyTorch Intra-op API로 설정한 실제 값은 Getter에서 확인한다. CPU Affinity는 프로세스가 실행될 수 있는 논리 CPU 집합이다.

| 환경 메타데이터 | 세 실행의 기록값 |
| --- | --- |
| PyTorch Intra-op | 5 |
| PyTorch Inter-op | 6 |
| `OMP_NUM_THREADS` | `1` |
| CPU Affinity | 0–5 |
| CPU 논리 코어 수 | 6 |

### 최초 실행과 추가 Warm-up

이미지 디코딩을 마친 뒤 `YOLO(...)` 생성 시간을 별도로 측정한다. 원본 모델의 FP32 변환 시간도 따로 기록한다. 최초 `predict`에는 Predictor 생성, 모델 복제·장치 준비, fusion, 내부 Warm-up 등 초기 비용이 포함될 수 있다. 이후 사용자가 지정한 추가 Warm-up을 수행하고 통계용 반복을 시작한다. `--warmup 0`도 최초 호출을 생략하지 않는다. 추가 Warm-up은 안정 상태에 접근하기 위한 준비이며 안정화 자체를 보장하지 않는다.

### CUDA 비동기 실행과 Synchronization

CUDA 작업은 Python 호출 반환 시 완료되지 않을 수 있다. GPU 측정은 `torch.cuda.synchronize(요청 장치)` → `time.perf_counter()` → `predict()` → 같은 장치 동기화 → 종료 시각 순서다. 시작 전 동기화는 측정 밖, 종료 동기화는 측정 안에 있다. 최초 호출도 같은 방식이며, 첫 시작 전 동기화에서 발생할 수 있는 CUDA 컨텍스트 초기화는 최초 predict 시간에서 제외된다. 모델 생성 시간은 CPU 체크포인트 로드 구간을 측정한다. [PyTorch CUDA 비동기 실행](https://docs.pytorch.org/docs/2.8/notes/cuda.html#asynchronous-execution)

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
- CV(Coefficient of Variation): `100 × Std / Mean`. `summary.json`의 원시 통계에서 계산한 백분율이다.
- FPS 환산: `1000 / Mean_latency_ms`. 각 지표별 평균으로 계산하며 개별 FPS의 평균이 아니다. 평균이 0이면 JSON `null`이다. `inference_ms` 기준은 추론 구간만, `wall_clock_ms` 기준은 메모리 predict 호출 기준이다. 실제 영상 스트리밍 FPS가 아니다.
- Speedup: 동일 지표의 `CPU Mean / GPU Mean`. 예를 들어 전체 predict 비교에는 양쪽 `wall_clock_ms.mean`을 사용한다. 서로 다른 구간의 평균을 섞지 않는다. 코드는 한 장치의 통계만 저장하며 Speedup은 두 실행 결과로 계산한다.

## 구현 방법

[inference.py](../src/yolo/inference.py)의 프로젝트 루트 기준 경로 함수를 재사용하고, 로컬 파일 검증·캐시 환경변수·실제 Predictor 장치 확인 방식을 따른다. Python 표준 라이브러리와 기존 설치 패키지만 사용한다. `--help`와 인자 검증은 Ultralytics/PyTorch import 전에 처리한다.

상대 경로는 현재 디렉터리와 무관하게 프로젝트 루트 기준이다. `~` 및 절대 경로를 지원한다. 모델·이미지가 없거나 모델이 `.pt`가 아니면 다운로드 없이 종료한다. 출력은 프로젝트 내부로 제한하며 심볼릭 링크는 정규화한다. 결과 파일의 심볼릭 링크, 입력과 같은 파일 및 입력의 하드 링크 덮어쓰기를 거부한다. 설정·임시·모델 캐시도 `.cache/` 아래로 지정하고 자동 설치·온라인 확인과 CUDA 디스크 캐시를 끈다.

## 초기 탐색 벤치마크

첫 반복 벤치마크에서는 FP32 Tensor, 정사각형 입력과 반복 횟수를 맞췄다. GPU 경로의 Intra-op은 1로, CPU 경로의 5와 달랐고 GPU에서는 기존 `cudnn_allow_tf32=True`가 기록되었다. `cuda_matmul_allow_tf32`는 `False`였다.

| 항목 | CPU | GPU |
| --- | ---: | ---: |
| Intra-op Threads | 5 | 1 |
| Inter-op Threads | 6 | 6 |
| Tensor dtype | FP32 | FP32 |
| cuDNN TF32 | 해당 없음 | 허용 |
| Mean Wall-clock | 891.373 ms | 38.579 ms |
| Median | 909.991 ms | 38.508 ms |
| P95 | 1,144.582 ms | 38.963 ms |
| Std | 185.606 ms | 0.279 ms |
| CV | 20.82% | 0.72% |

평균 기준 GPU Speedup은 Wall-clock 23.11배, Inference 30.94배였다. 스레드 수와 연산 정책이 함께 달랐으므로 탐색 결과로 보존했다. 장치 비교의 기준선에는 아래의 동일 IEEE FP32 조건을 사용한다. 기존 JSON과 CSV는 `.cache/benchmarks/yolo26n_cpu/`, `.cache/benchmarks/yolo26n_gpu/`에 있다.

## 통제 벤치마크 결과

세 `summary.json`과 실행별 100개 CSV 행을 대조했다. GPU 실행에서는 Predictor와 입력 Tensor가 모두 `cuda:0`였고 장치 이름은 `Orin`이었다.

| Wall-clock 지표 | CPU IEEE | GPU IEEE | GPU cuDNN Conv TF32 허용 |
| --- | ---: | ---: | ---: |
| Mean | 752.857 ms | 37.081 ms | 39.214 ms |
| Median | 776.846 ms | 36.840 ms | 38.885 ms |
| P95 | 970.536 ms | 38.218 ms | 43.161 ms |
| Std | 156.240 ms | 0.605 ms | 1.310 ms |
| CV | 20.75% | 1.63% | 3.34% |
| 평균 지연 시간 기준 FPS 환산 | 1.328 | 26.968 | 25.501 |

단계별 통계는 단위가 모두 ms이며, 각 셀은 **Mean / Median / P95 / Std** 순서다. Stages Total은 반복마다 세 단계를 합한 뒤 통계를 계산했다.

| 단계 | CPU IEEE | GPU IEEE | GPU cuDNN Conv TF32 허용 |
| --- | ---: | ---: | ---: |
| Preprocessing | 9.534 / 8.525 / 16.562 / 3.059 | 6.181 / 6.172 / 6.301 / 0.072 | 6.507 / 6.495 / 6.705 / 0.098 |
| Inference | 737.827 / 759.295 / 955.040 / 154.857 | 27.141 / 26.939 / 28.108 / 0.514 | 28.835 / 28.520 / 32.448 / 1.225 |
| Postprocessing | 3.950 / 3.727 / 5.233 / 0.684 | 2.869 / 2.865 / 2.971 / 0.058 | 2.959 / 2.955 / 3.023 / 0.056 |
| Stages Total | 751.311 / 774.862 / 968.046 / 156.179 | 36.191 / 35.959 / 37.299 / 0.591 | 38.301 / 37.971 / 42.143 / 1.303 |

## Precision Policy별 Raw Output 수치 비교

[compare_precision.py](../src/yolo/compare_precision.py)는 IEEE 정책에서 벤치마크와 같은 설정으로 `predict()`를 한 번 호출해 FP32 모델을 준비하고, 전처리된 CUDA 입력 `(1, 3, 640, 640)`을 캡처한다. 같은 fusion·eval 모델과 동일한 입력의 복제본으로 `ieee` → `cudnn-conv-tf32` 순으로 실행한다. 정책별 11회 Warm-up Forward 후 한 번씩 출력을 수집했다. JSON에서 두 입력의 SHA-256, 모델 파라미터·버퍼 SHA-256, 실제 장치와 dtype, Getter가 의도한 실험 조건에 맞음을 확인했다.

Native 모델의 반환값 `forward(input)[1]`에서 NMS·Top-k 이전의 `boxes`, `scores`, `feats`를 수집한다. 대응 Tensor의 Shape와 dtype을 확인하고 FP64로 변환한 CPU 값에서 오차를 계산한다. 전체 집계는 `feats`를 포함한 모든 Tensor 원소에 동일한 가중치를 준다.

| 지표 | 정의 | 전체 결과 |
| --- | --- | ---: |
| Compared Elements | 비교한 Tensor의 원소 합 | 1,422,400 |
| Maximum Absolute Error | 원소별 절대 차이 중 최댓값 | 0.2471410632 |
| Mean Absolute Error | 원소별 절대 차이의 평균 | 0.0023938605 |
| RMSE | 원소별 제곱 차이 평균의 제곱근 | 0.0044883201 |
| Cosine Similarity | 두 벡터의 내적을 두 벡터 노름의 곱으로 나눈 값 | 0.9999999344 |
| Exact Equality | 대응 Tensor 모두 `torch.equal`을 만족하는지 여부 | `False` |

| Raw Tensor | Shape | 원소 수 | 최대 절대 오차 | 평균 절대 오차 | RMSE | Cosine Similarity | Exact Equality |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `boxes` | (1, 4, 8400) | 33,600 | 0.2144775391 | 0.0027910014 | 0.0062762270 | 0.9999981851 | `False` |
| `scores` | (1, 80, 8400) | 672,000 | 0.1190586090 | 0.0043337567 | 0.0062046716 | 0.9999999411 | `False` |
| `feats[0]` | (1, 64, 80, 80) | 409,600 | 0.0308238268 | 0.0005107490 | 0.0010220159 | 0.9999990041 | `False` |
| `feats[1]` | (1, 128, 40, 40) | 204,800 | 0.2471410632 | 0.0006167518 | 0.0018378251 | 0.9999959452 | `False` |
| `feats[2]` | (1, 256, 20, 20) | 102,400 | 0.0700294971 | 0.0006196432 | 0.0018236324 | 0.9999977049 | `False` |

전체 벡터의 방향은 매우 유사했고, 가장 큰 원소 차이는 `feats[1]`에서 관측됐다. 이 지표의 단위는 각 Raw Tensor의 값 범위를 따르므로 `boxes` 오차를 원본 이미지의 픽셀 좌표 차이로 해석할 수 없다. GPU 정책 간 후처리된 Detection의 일치 여부는 아래 추가 실험에서 확인했고, 정답 기반 데이터셋 mAP는 별도 [COCO 500장 평가](yolo_precision_evaluation.md)에서 확인했다. 정책별 출력을 고정 순서로 한 번씩만 수집했고 결정론적 연산도 활성화하지 않았으므로 실행 순서와 동일 정책 내 비결정성의 영향을 분리할 수 없다.

## Precision Policy별 최종 Detection 비교 (추가 실험)

2026-12-18 00:59 UTC에 시작한 추가 비교의 결과는 `.cache/benchmarks/yolo26n_precision_comparison/detections_20261218_005901_198733/comparison.json`에 있다. 실행 명령은 JSON의 `command`에 기록된 `.venv/bin/python src/yolo/compare_precision.py`이며 기본 인자를 사용했다. 위 Raw Output 비교와 동일한 FP32 CUDA 입력, 모델 및 정책 순서로 실행했다. JSON에서 입력과 모델 파라미터·버퍼의 SHA-256이 두 정책에서 일치하고, 실제 장치는 `cuda:0`, dtype은 `torch.float32`, 정책별 Warm-up Forward는 11회, 출력 수집은 1회였음을 확인했다.

수집한 Forward 결과에 최초 `predict()`의 `DetectionPredictor.postprocess()`와 `finalize_results()`를 적용했다. 후처리 설정은 `conf=0.25`, `iou=0.5`, `max_det=1000`, `agnostic_nms=False`이며 두 정책 모두 `postprocess_nms_bypassed=False`로 기록됐다. 최종 Bounding Box는 원본 이미지(810 × 1080) 기준 `xyxy` 픽셀 좌표로 비교했다.

정책 간 동일 클래스이며 IoU(Intersection over Union) ≥ 0.5인 후보를 IoU 내림차순으로 정렬하고, 아직 대응되지 않은 양쪽 탐지만 순차적으로 연결하는 greedy 일대일 대응을 적용했다. IoU가 같으면 IEEE 정책의 인덱스, cuDNN Convolution TF32 허용 정책의 인덱스 순으로 정렬한다. 대응 기준 IoU와 후처리 NMS의 IoU 설정은 별개의 값이다.

| 지표 | GPU IEEE FP32 | GPU cuDNN Conv TF32 허용 |
| --- | ---: | ---: |
| 사람 (`person`) | 4 | 4 |
| 버스 (`bus`) | 1 | 1 |
| 전체 Detection | 5 | 5 |
| 미대응 Detection | 0 | 0 |

| 대응 쌍 비교 지표 | 결과 |
| --- | ---: |
| 일대일 대응 수 | 5/5 |
| 최소 IoU | 0.9907825 |
| 최대 좌표 절대 차이 (전체 대응 쌍의 `xyxy` 성분 기준) | 1.119140625 px |
| 최대 Confidence 절대 차이 | 0.0004454851 |

단일 `bus.jpg`에서 최종 탐지 5개 모두 같은 클래스의 Bounding Box에 대응됐으며 위치와 Confidence 차이가 작았다. 대응 IoU는 두 정책의 탐지 결과 사이에서 계산했다. 이 단일 이미지 실험에서는 정답 Annotation을 사용하지 않았다. 정답 기반 mAP는 [Lab 04-D](yolo_precision_evaluation.md), 실제 TF32 연산 사용 여부는 별도 커널 추적에서 확인했다.

## 하드웨어 자원 관측

### 기존 통제 실험의 유휴 상태 기록

제공된 `tegrastats` 실험 기록에는 실행 전후 유휴 상태에서 관측한 다음 범위가 있다. 로컬에서 해당 원본 로그는 확인하지 못했다.

| 지표 | 유휴 상태 관측값 |
| --- | --- |
| RAM | 약 2.96–2.99 GB / 7.62 GB |
| SWAP | 약 36–40 MB |
| CPU 사용률 / GPU 사용률 | 약 0–4% / 0% |
| CPU 온도 / GPU 온도 | 약 46–48°C / 48–50°C |
| 전력 | 약 3 W |

이 Snapshot은 실행 전후의 유휴 상태를 보여 준다. 기존 조건별 100회 통제 실험 중 GPU 사용률·전력·온도 시계열은 미측정이며, 세 JSON의 `power_mode_clocks_temperature`도 `미측정`이다.

### GPU IEEE FP32 1,000회 반복 자원 측정 (추가 실험)

GPU IEEE FP32 조건에서 반복 횟수를 1,000회로 늘려 별도로 실행하고 `tegrastats` 로그의 자원 상태를 대조했다. 기존 A·B·C 통제 실험의 통계와 구분한다. `summary.json`의 실제 장치 및 입력 Tensor 장치는 `cuda:0`, GPU 이름은 `Orin`이며 모든 FP32 정책 Getter는 `ieee`였다. 모델·입력, FP32 dtype, 640 × 640 입력, 배치 1, `rect=False`, `conf=0.25`, 최초 호출 1회, 추가 Warm-up 10회 및 스레드 5/6은 기존 통제 실험의 GPU IEEE 조건과 동일하다. 패키지 버전도 통제 실험과 일치한다.

원본 기록은 다음 두 경로에 있다.

- 자원 시계열: `.cache/benchmarks/yolo26n_resources_20261217_194053/tegrastats.log`
- 반복 측정: `.cache/benchmarks/yolo26n_gpu_ieee_resources_20261217_194058/` (`summary.json`, `measurements.csv`)

CSV의 1,000개 `wall_clock_ms` 값을 평균한 결과 **36.978 ms**이며 JSON의 평균(36.97844258699956 ms)과 일치한다. 반복 Wall-clock 합계는 약 36.978초다. JSON의 `started_at_utc`는 2026-12-18 00:41:07.927189 UTC(현지 시각 2026-12-17 19:41:07.927189)이며 이미지 로딩 직전 시각이다. 통계용 반복의 정확한 시작·종료 시각은 저장되지 않았다.

`tegrastats.log`에서 부하의 변화와 반복 소요 시간을 근거로 현지 시각 **2026-12-17 19:41:12~19:41:50**을 추정 부하 구간으로 사용했다. 양 끝 초에 해당하는 표본을 모두 포함한 190개 로그 행을 집계했다. 정확한 `tegrastats` 실행 명령은 기록에 없으며, 로그 행의 시간 분포는 약 200 ms 간격에 해당한다.

| 자원 지표 | 추정 부하 구간의 관측값 |
| --- | ---: |
| GPU 사용률 (`GR3D_FREQ`) 평균 | 64.58% |
| 시스템 RAM 사용량 최대 | 3,272 MB |
| GPU 온도 (`gpu@`) 최대 | 50.562°C |
| 보드 입력 전력 (`VDD_IN`) 평균 | 8.27426 W |
| 보드 입력 전력 (`VDD_IN`) 최대 | 8.580 W |
| Swap 사용량 | 0 MB |

평균은 선택 구간의 표본에 대한 산술평균이다. `VDD_IN`은 각 로그 행의 `/` 앞 현재 전력값(mW)을 사용하고 1,000으로 나눠 W로 환산했다. GPU 사용률과 온도는 GPU 부하 상태를 보여 주며 RAM과 보드 입력 전력은 시스템 전체 측정값이다. 모델 또는 GPU 단독의 메모리·전력으로 귀속할 수 없다.

추정 구간에는 초기화·Warm-up·반복 종료 전후의 표본이 포함될 수 있다. 개별 추론과 자원 표본의 시간 대응은 미확인이다. 이 결과는 GPU IEEE FP32 실행 중의 자원 상태를 관측한 것으로, 기존 세 통제 실험 또는 다른 정책의 자원 사용량과 직접 비교할 수 없다. 추가 실행의 JSON에서도 `power_mode_clocks_temperature`는 `미측정`이며, 이번 외부 로그의 온도·전력 관측과 별도로 실제 전력 모드 및 클럭 설정은 확인하지 않았다.

## TF32 커널 추적

### 실험 조건

[profile_tf32.py](../src/yolo/profile_tf32.py)로 IEEE와 cuDNN Convolution TF32 허용 정책을 각각 독립 실행했다. 기존 벤치마크와 동일한 `yolo26n.pt`, `bus.jpg`를 사용하고 IEEE 정책의 `predict()` 1회로 fusion·eval 모델과 실제 FP32 입력을 준비했다. 정책별 Warm-up Forward 10회 이후 NVTX 범위 `yolo26n_forward`의 단일 native Forward를 Nsight Compute로 수집했다. 모델 내부 Detect Head까지 포함하며 Predictor 후처리는 범위 밖이다.

| 항목 | 두 실행의 공통 기록 |
| --- | --- |
| 장치 및 라이브러리 | `cuda:0` (Orin, CC 8.7), PyTorch 2.8.0, CUDA 12.6, cuDNN 9.3.0, Ultralytics 8.4.244 |
| 입력 | `(1, 3, 640, 640)`, `torch.float32`, Batch Size 1, `rect=False` |
| 스레드 및 cuDNN | Intra-op 5 / Inter-op 6, benchmark 및 deterministic 비활성화 |
| 모델·입력 동일성 | 양쪽 metadata의 파라미터·버퍼 SHA-256과 입력 SHA-256 일치 |
| 정책 | 요청·실제 Getter 일치, TF32 허용 실행에서 `cudnn.conv`만 `tf32`, `NVIDIA_TF32_OVERRIDE=null`(미설정) |

2026-12-18 UTC의 다음 두 실행을 근거로 사용한다. 디렉터리마다 `metadata.json`, `forward.ncu-rep`, `kernels.csv`가 있다.

- IEEE(01:34 시작): `.cache/profiles/yolo26n/ieee_xlpMV9qU/`
- cuDNN Conv TF32 허용(01:40 시작): `.cache/profiles/yolo26n/tf32_qbJGtyXB/`

사용자가 알려 준 다른 GPU 작업과 겹쳤던 이전 프로파일(`ieee_RSB2b5bt/`, `tf32_BSzrYaiE/`)은 근거에서 제외했다.

### 실제 결과 및 해석

`kernels.csv`에서 ID가 있는 커널 실행 행을 집계했다. TF32 입력·FP32 출력 Tensor 연산 카운터 `sm__ops_path_tensor_src_tf32_dst_fp32.sum`을 실행별로 합산하고, 카운터가 양수인 행의 개수를 세었다.

| 지표 | IEEE FP32 | cuDNN Conv TF32 허용 |
| --- | ---: | ---: |
| TF32 연산 수 합계 | 0 | 5,495,586,816 |
| 전체 커널 실행 수 | 392 | 434 |
| TF32 연산 수 양수인 커널 실행 | 0/392 | 76/434 |
| TF32 양수 커널 실행 개수 비율 | 0% | 17.51% |

새 프로파일에서 IEEE 정책의 TF32 연산은 0이었고 TF32 허용 정책은 양수였으므로 해당 Forward에서 실제 TF32 연산 사용을 확인했다. 17.51%는 `76 / 434 × 100`으로 계산한 커널 실행 개수의 비율이다. 시간 점유율이나 전체 연산량 중 TF32의 비율을 뜻하지 않는다.

프로파일링 시간은 벤치마크 성능 비교에서 제외한다. `kernels.csv`에 GPU 캐시가 통제되지 않고 GPU 클럭은 변경되지 않았다는 경고가 기록되어 있다. 커널 추적 결과는 별도의 native Forward 한 번에 해당하며 과거 100회 `predict()` 벤치마크의 지연 증가 원인은 이 결과로 확정할 수 없다. COCO 500장 평가의 모든 Forward를 추적한 결과도 아니다.

## 결과 분석

### 장치 및 Precision Policy 비교

동일 IEEE FP32에서 GPU Speedup은 `CPU Mean Wall-clock / GPU Mean Wall-clock`으로 계산했다. 752.857 ms를 37.081 ms로 나누면 약 **20.30배**다.

GPU에서 cuDNN Convolution TF32를 허용한 실행의 평균 Wall-clock은 39.214 ms로 IEEE FP32의 37.081 ms보다 **5.75%** 높았다. Inference 평균도 27.141 ms에서 28.835 ms로 **6.24%** 높았다. 이번 실행에서는 TF32 허용에 따른 지연 시간 개선이 관측되지 않았다. Getter의 `cudnn.conv=tf32`는 정책이 적용됐음을 보여 준다. 후속 커널 추적에서 실제 TF32 연산을 확인했지만, 이전 벤치마크와는 별도 실행이므로 당시 지연 시간 증가의 원인이나 TF32의 일반적인 성능은 판단할 수 없다.

### CPU 변동성

CPU의 Wall-clock CV는 초기 탐색에서 20.82%, 스레드를 통제한 실행에서 20.75%였다. 공통 스레드 수를 적용한 뒤에도 CPU 지연 시간의 상대 변동은 비슷했다. 통제 실행의 Inference Std는 154.857 ms로 전체 Wall-clock Std 156.240 ms에 가까웠다. CPU CSV에서 Inference와 Wall-clock의 Pearson 상관계수는 약 0.9998로, 추론 단계가 전체 지연 시간의 변동을 대부분 설명한다. DVFS, CPU Scheduling, 백그라운드 부하와 Thread Contention은 가능한 요인이며 각 요인의 영향을 따로 측정하지 않았다.

## 출력 데이터 구조와 덮어쓰기

다음은 반복 벤치마크·수치 비교·자원 측정의 실제 출력 경로다. 커널 추적 파일은 위에 기록한 별도 `.cache/profiles/yolo26n/`의 실행 경로에 있다. 반복 벤치마크의 기본 출력 경로는 장치 및 Precision Policy 기준이며 현재 Precision 비교 스크립트는 `--output` 생략 시 전용 결과 루트 아래에 시각별 디렉터리를 생성한다.

```text
.cache/benchmarks/
├── yolo26n_cpu_controlled/
│   ├── measurements.csv
│   └── summary.json
├── yolo26n_gpu_ieee/
│   ├── measurements.csv
│   └── summary.json
├── yolo26n_gpu_cudnn_tf32/
│   ├── measurements.csv
│   └── summary.json
├── yolo26n_resources_20261217_194053/
│   └── tegrastats.log
├── yolo26n_gpu_ieee_resources_20261217_194058/
│   ├── measurements.csv
│   └── summary.json
└── yolo26n_precision_comparison/
    ├── comparison.json
    └── detections_20261218_005901_198733/
        └── comparison.json
```

현재 코드는 결과 파일이 이미 있으면 종료하며, 새 파일도 배타적으로 생성한다. 벤치마크는 CSV와 JSON을 순차 저장하므로 중단 시 CSV만 생길 수 있다. Precision 비교 출력은 전용 결과 루트 또는 그 하위 경로로 제한된다. 결과는 `.gitignore`의 `.cache/` 규칙으로 제외한다.

| CSV 열 | 의미 |
| --- | --- |
| `iteration` | 1부터 시작하는 통계용 반복 번호 |
| `preprocess_ms`, `inference_ms`, `postprocess_ms` | `Results.speed` 단계별 시간 |
| `stages_total_ms` | 세 단계 시간의 합 |
| `wall_clock_ms` | predict 전체 Wall-clock |
| `detections` | 결과 Bounding Box 수 |

| `summary.json` 키 | 내용 |
| --- | --- |
| `started_at_utc`, `command` | 이미지 로딩 직전 UTC 시각 및 Python 실행 경로·인자 |
| `environment` | 실제 패키지·플랫폼·CUDA 빌드 버전, GPU 이름 또는 null, 스레드·FP32 Getter·CPU Affinity, 자원 조건 미측정 표시 |
| `settings` | 절대 입력·출력 경로, 요청·실제 장치, FP32·배치·패딩·반복 설정, 원본 HWC, 최초 실제 입력 Shape·dtype·장치 |
| `startup_ms` | `model_creation`, `fp32_conversion`, `first_predict` |
| `statistics_ms` | 다섯 지연 지표별 `mean`, `median`, `std`, `p95`, `min`, `max`, `fps_from_mean` (FPS만 초당 환산 단위) |
| `definitions`, `timing_scope` | 계산식, 측정 경계 및 제외 항목 |

`comparison.json`은 `settings`에 모델·이미지 해시, `policies`에 정책별 설정과 모델·입력 검증 결과, `comparison.tree` 및 `comparison.aggregate`에 Tensor별 구조와 전체 오차 지표를 저장한다. 최종 Detection 비교를 추가한 JSON의 `detection_comparison`에는 대응 방법과 임계값, 정책별 탐지 목록, 대응 쌍별 IoU·좌표·Confidence 차이 및 미대응 탐지 목록이 기록된다.

## 검증 결과와 트러블슈팅

초기 구현에서는 표준 라이브러리 기반으로 Python 문법, `--help`, 인자·경로 유효성, 대역 predict의 CPU/GPU 동기화 순서와 출력 구조를 검사했다. 가상 데이터 `[1, 2, 3, 4, 5]`의 Mean=3, Median=3, 모집단 Std=√2, P95=4.8을 검사하는 이전 버전의 스크립트와 통과 기록은 `.cache/benchmark_checks/`의 `verify.py`와 `verification.log`에 있다. 위 실측 표는 실제 CPU·GPU 추론에서 생성된 CSV와 JSON에 근거한다.

- 장치, 입력 FP32, 스레드 또는 정책 Getter 불일치로 종료되면 요청 인자, 설치 버전, 일반 SSH의 장치 접근을 확인한다.
- 이미지 디코딩에 실패하면 기존 로컬 파일의 형식과 내용을 확인한다.
- 샌드박스의 CUDA 오류 999는 [일반 SSH와 샌드박스의 장치 접근 차이](cuda_basics.md#실행-환경-비교-및-원인-판단)를 확인한다.
- 출력 충돌이나 저장 오류가 발생하면 프로젝트 내부의 새 출력 경로를 사용하고 JSON과 CSV가 모두 생성됐는지 확인한다.
- 초기 벤치마크 환경 조회 당시 `command -v nsys` 및 `command -v ncu`로 두 도구를 찾지 못했다. 이후 Nsight Compute로 위의 커널 추적을 수행했으며 두 정책의 TF32 연산 카운터를 확인했다.

## 한계

지연 시간 분포는 이 Jetson의 단일 이미지·Batch Size 1·실험별 1개 실행에 한정된다. 영상 스트리밍 처리량이나 입력 다양성의 영향은 별도로 측정해야 한다. 전력 모드와 클럭, 백그라운드 부하 및 열 상태의 영향은 결과에서 분리할 수 없다. 다른 체크포인트와 Ultralytics 버전의 호환성은 미검증이다. 반복 벤치마크는 모델과 이미지 경로를 기록하며 SHA-256은 별도 Raw Output 비교에서 수집한다. 전체 의존성 Lockfile은 없다.

후속 과제는 다음과 같다.

- 반복 커널 추적과 벤치마크 시점의 부하·클럭 통제를 통한 지연 시간 차이의 원인 분석.
- COCO val2017 전체 5,000장 및 공식 COCO API 평가, 정책별 반복 정확도 검증. 현재 고정 표본 500장의 내부 평가 결과는 [Lab 04-D](yolo_precision_evaluation.md)에 있다.
- 반복 측정의 시작·종료 시각을 기록하고 `tegrastats`와 시간 기준을 맞춰 정확한 부하 구간의 자원 사용량 집계.

## 재현 방법

### 통제 벤치마크

재현 명령은 Jetson의 일반 SSH 터미널에서 프로젝트 루트와 기존 `.venv`를 사용한다. `--output`에 새 경로를 지정해 원본을 보존한다.

```bash
.venv/bin/python -B src/yolo/benchmark.py --help
benchmark_output=".cache/benchmarks/reproduction_$(date -u +%Y%m%dT%H%M%S)"
benchmark_args=(--model models/yolo26n.pt --source .cache/samples/bus.jpg
  --threads 5 --interop-threads 6 --imgsz 640 --conf 0.25 --warmup 10 --iterations 100)

# A · CPU IEEE FP32
.venv/bin/python -B src/yolo/benchmark.py "${benchmark_args[@]}" \
  --device cpu --precision-policy ieee --output "$benchmark_output/cpu_controlled"

# B · GPU IEEE FP32
.venv/bin/python -B src/yolo/benchmark.py "${benchmark_args[@]}" \
  --device 0 --precision-policy ieee --output "$benchmark_output/gpu_ieee"

# C · GPU FP32 + cuDNN Convolution TF32 허용
.venv/bin/python -B src/yolo/benchmark.py "${benchmark_args[@]}" \
  --device 0 --precision-policy cudnn-conv-tf32 --output "$benchmark_output/gpu_cudnn_tf32"

wc -l "$benchmark_output"/{cpu_controlled,gpu_ieee,gpu_cudnn_tf32}/measurements.csv
```

100회 반복의 CSV는 헤더를 포함해 101행이다. `summary.json`에서 실제 Predictor 장치와 최초 관찰 Tensor의 장치가 A에서 `cpu`, B·C에서 `cuda:0`이고 dtype이 모두 `torch.float32`인지 확인한다. 입력 Shape, 공통 설정 및 정책별 Getter도 함께 대조한다.

### Raw Output 및 최종 Detection 비교

재현 시 비교 스크립트는 전용 결과 루트 아래의 새 경로를 사용한다.

```bash
.venv/bin/python -B src/yolo/compare_precision.py \
  --device 0 --threads 5 --interop-threads 6 --warmup 10 \
  --output ".cache/benchmarks/yolo26n_precision_comparison/reproduction_$(date -u +%Y%m%dT%H%M%S)"
```

### GPU IEEE FP32 1,000회 반복 자원 측정

`summary.json`에 기록된 실행 명령은 다음과 같다. 아래 명령은 기존 기록이며, 향후 재현 시에는 `--output`에 새로운 경로를 지정한다.

```bash
.venv/bin/python src/yolo/benchmark.py \
  --device 0 --precision-policy ieee --threads 5 --interop-threads 6 \
  --warmup 10 --iterations 1000 \
  --output .cache/benchmarks/yolo26n_gpu_ieee_resources_20261217_194058
```

### TF32 커널 추적 재현 및 집계

원본 `metadata.json`의 `command`에는 [profile_tf32.py](../src/yolo/profile_tf32.py)를 `.venv/bin/python`으로 호출한 명령이 있다. Nsight Compute를 통해 정책별 `--precision-policy ieee` 및 `--precision-policy cudnn-conv-tf32`와 각각 새 `--output` 디렉터리를 지정하고, NVTX 범위 `yolo26n_forward`의 `sm__ops_path_tensor_src_tf32_dst_fp32.sum` 카운터를 수집한다. 당시 Nsight Compute 외부 호출의 전체 명령과 도구 버전은 원본 metadata에 기록되지 않았다. 향후 프로파일링에 관리자 권한이 필요하면 개발 규칙에 따라 별도 승인을 받는다.

기존 CSV의 집계는 프로젝트 루트에서 다음 읽기 전용 명령으로 재현할 수 있다.

```bash
python3 -B - <<'PYTHON'
import csv
from pathlib import Path

root = Path(".cache/profiles/yolo26n")
metric = "sm__ops_path_tensor_src_tf32_dst_fp32.sum"
for name in ("ieee_xlpMV9qU", "tf32_qbJGtyXB"):
    with (root / name / "kernels.csv").open() as file:
        reader = csv.DictReader(line for line in file if line.startswith('"'))
        counts = [int(row[metric].replace(",", "")) for row in reader if row["ID"]]
    positive = sum(count > 0 for count in counts)
    print(name, sum(counts), f"{positive}/{len(counts)}", f"{positive / len(counts):.2%}")
PYTHON
```

## 참고 자료

- [COCO Precision Policy 정확도 비교](yolo_precision_evaluation.md)
- [기존 단일 이미지 추론 기록](yolo_inference.md)
- [PyTorch 및 YOLO 환경 구성](pytorch_inference.md)
- [개발 규칙](../AGENTS.md)
- [Jetson Orin의 Tegrastats 지표](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)
- 로컬 API 확인: `.venv/lib/python3.10/site-packages/ultralytics/engine/model.py`, `engine/predictor.py`, `engine/results.py`, `nn/autobackend.py`, `utils/ops.py`
