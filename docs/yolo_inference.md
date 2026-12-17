# Lab 04-B: YOLO26n Python 객체 탐지 파이프라인

## 실험 목적

기존 YOLO26n 모델과 테스트 이미지로 단일 이미지 객체 탐지 파이프라인을 구현한다. 탐지 결과를 터미널, Bounding Box를 그린 이미지, JSON으로 확인하고 각 단계의 역할을 이해한다. 반복 벤치마크는 구현하지 않는다.

CLI GPU Smoke Test에 이어 [Python 코드](../src/yolo/inference.py)의 실제 GPU·CPU 단일 이미지 추론 검증을 완료했다. 장치 기록 오류 수정 후 GPU는 `cuda:0`, CPU는 `cpu`로 확인되었고, 양쪽 모두 Person 4개와 Bus 1개를 탐지하여 이미지·JSON을 저장했다. 이번 문서 갱신에서는 기존 결과 JSON만 읽었으며 추론을 재실행하지 않았다. CLI 기록과 Python 실행 결과는 구분한다.

## 실험 환경

| 항목 | 사용자 제공 환경 |
| --- | --- |
| 하드웨어 | NVIDIA Jetson Orin Nano Super 8GB |
| JetPack 기반 버전 / CUDA 툴킷 | 6.2.1 / 12.6.68 |
| Python / PyTorch / Torchvision | 3.10.12 / 2.8.0 / 0.23.0 |
| NumPy | 1.26.4 |
| Ultralytics | 8.4.244 (`ultralytics-opencv-headless`) |
| OpenCV Headless | 4.11.0.86 |
| 기존 모델 | `models/yolo26n.pt` |
| 기존 입력 | `.cache/samples/bus.jpg` |
| 공통 실행 조건 | FP32, `imgsz=640`, `conf=0.25`, Batch Size=1, `rect=True` |

의존성 및 GPU 환경 구성 기록은 [Lab 04-A](pytorch_yolo_setup.md)를 참고한다. 이번 작업에서는 기존 시스템과 `.venv`를 변경하지 않고, 패키지 설치·모델 다운로드·sudo·GPU 추론을 수행하지 않는다.

## 배경 지식

### CLI와 Python API

CLI는 `yolo predict` 명령에 인자를 전달하여 빠르게 동작을 확인하는 데 적합하다. Python API는 `YOLO(...).predict(...)`가 반환한 `Results`를 직접 다루므로 탐지 정보 출력, JSON 구성과 저장 위치를 코드로 제어할 수 있다. CLI 성공만으로 새 Python 코드의 저장·직렬화 동작까지 검증되는 것은 아니다.

### 추론 파이프라인

1. 입력 파일과 인자를 검증하고 OpenCV로 이미지 한 장을 읽는다.
2. 기존 로컬 `.pt` 모델을 로드한다.
3. 전처리(Preprocessing): 크기 조절과 패딩, 채널·차원 순서 변경, 정규화와 장치 전송 등으로 입력 Tensor를 준비한다.
4. 추론(Inference): 신경망으로 입력을 계산해 객체 후보를 예측한다.
5. 후처리(Postprocessing): 예측을 해석하고 임계값과 모델 방식에 따라 객체를 선별하며 원본 이미지 좌표로 복원한다. 후처리가 항상 별도의 NMS를 수행한다고 가정하지 않는다.
6. `Results`에서 탐지 정보와 단계별 시간을 읽고 원본 이미지에 박스를 그린 뒤 이미지·JSON을 저장한다.

`imgsz=640`은 입력 크기 설정값이다. `rect=True`에서는 원본 비율과 stride에 맞는 패딩을 사용하므로 실제 Tensor가 반드시 640×640인 것은 아니다. CLI 기록의 `(1, 3, 640, 480)`은 배치, 채널, 높이, 너비 순서다.

### Bounding Box와 Confidence

`xyxy`는 `[x1, y1, x2, y2]`이며 왼쪽 위와 오른쪽 아래 모서리 좌표다. 이미지 왼쪽 위가 원점이고 x는 오른쪽, y는 아래로 증가한다. `Results.boxes.xyxy`와 JSON의 `bbox_xyxy`는 **원본 이미지 기준 픽셀 좌표**다. 정규화된 0~1 좌표나 패딩된 Tensor 좌표가 아니며 소수일 수 있다.

Confidence는 모델이 해당 객체·클래스 예측에 부여한 점수다. 실제 정답 확률이나 데이터셋 정확도와 동일하지 않다. `--conf` 기본값 0.25는 탐지 결과를 선별할 임계값이며 정확도 평가 결과가 아니다.

### Results 객체

설치된 Ultralytics 소스의 `engine/results.py`와 `engine/model.py`를 읽어 API를 확인했다. 아래 실제 Python 실행에서는 탐지 정보와 단계별 시간이 JSON으로 저장되었다.

| 속성·메서드 | 사용 목적 |
| --- | --- |
| `boxes.cls` | 탐지별 클래스 ID |
| `boxes.conf` | 탐지별 Confidence |
| `boxes.xyxy` | 원본 이미지의 픽셀 좌표 |
| `names` | 클래스 ID에 대응하는 이름 |
| `orig_shape` | 원본 이미지 높이·너비 |
| `speed` | `preprocess`, `inference`, `postprocess`의 이미지당 시간(ms) |
| `cpu()` | 결과 Tensor를 CPU로 옮겨 Python 값으로 변환 |
| `plot()` | Bounding Box·클래스·Confidence를 그린 이미지 반환 |

## 구현 방법

### 경로와 실행 조건

- 기본 모델은 `models/yolo26n.pt`, 입력은 `.cache/samples/bus.jpg`, 출력은 `.cache/runs/yolo26n_python`이다.
- 모든 상대 경로는 실행 위치와 관계없이 프로젝트 루트를 기준으로 한다. `~` 및 절대 경로도 지원한다. 사용자 지정 입력은 기존 로컬 파일만 허용하며 출력은 프로젝트 내부 절대 경로로 정규화한다.
- 모델과 입력 파일이 없으면 종료한다. 모델은 `.pt` 객체 탐지 모델로 제한하고, 입력을 OpenCV 배열로 전달하여 URL·동영상·디렉터리 입력 및 자동 샘플 다운로드에 의존하지 않는다.
- `--device 0` 또는 `--device cpu`처럼 단일 장치를 선택한다. GPU 요청이 실패하면 CPU로 자동 재시도하지 않는다.
- 모델을 float32로 변환하고 현재 버전이 지원하는 `quantize=32`로 FP32를 지정한다. Deprecated 경고가 발생하는 `half=False`는 사용하지 않는다. FP16·양자화 선택 옵션이나 반복 벤치마크는 제공하지 않는다.
- 실제 추론용 모델의 `model.predictor.device`를 결과 Tensor의 CPU 이동 전에 기록한다. 요청한 CPU 또는 CUDA 인덱스와 다르면 명확한 오류로 종료하고 결과를 저장하지 않는다. 기존 JSON 형식은 유지한다.
- Ultralytics import 전에 `YOLO_CONFIG_DIR`를 `.cache/ultralytics`로 지정한다. 현재 설치 버전은 여기에 `Ultralytics` 하위 디렉터리를 붙여 설정을 저장한다. 캐시와 임시 파일 경로도 프로젝트 내부로 지정하고 CUDA 디스크 캐시는 비활성화한다.
- `YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`를 설정하여 자동 패키지 설치와 온라인 확인을 억제한다. 기존 모델 파일만 사용한다. `--help`는 외부 라이브러리 import·설정 디렉터리 생성 전에 처리된다.
- `show=False`로 GUI를 표시하지 않고, Ultralytics 자동 저장은 `save=False`로 끈다.

### 이미지 및 JSON 저장

출력 디렉터리에 `annotated.jpg`와 `detections.json`을 직접 저장한다. 이미지는 `result.plot()` 결과를 `cv2.imwrite()`로 저장하고, JSON은 같은 `Results`에서 추출한 탐지 정보를 사용한다. 객체가 없으면 탐지 목록은 빈 배열이며 원본에 해당하는 이미지도 저장한다.

같은 출력 경로로 다시 실행하면 두 결과 파일을 덮어쓴다. 자동으로 번호가 붙은 디렉터리를 만들지 않는다. 입력 파일 자체나 출력 파일의 심볼릭 링크를 덮어쓰는 경우는 거부한다. 두 파일은 차례로 저장하므로 저장 중 실패하면 일부 파일만 갱신될 수 있다.

| JSON 키 | 내용 |
| --- | --- |
| `model`, `source` | 실제 입력 파일의 절대 경로 |
| `device_requested`, `device` | 요청 장치와 모델의 실제 실행 장치 |
| `precision` | FP32 설정 |
| `imgsz`, `confidence_threshold` | 입력 크기 설정과 Confidence 임계값 |
| `original_image_size` | 원본 이미지 너비·높이 |
| `bbox_format`, `bbox_coordinate_system` | `xyxy`, `original_image_pixels` |
| `speed_ms`, `timing_scope` | 단계별 시간과 측정 범위 설명 |
| `detections` | 객체별 `class_id`, `class_name`, `confidence`, `bbox_xyxy` |

터미널에도 같은 객체별 정보를 출력한다. Confidence는 터미널에서 소수 6자리로 표시하며 JSON에서는 별도 반올림하지 않는다.

## 실행 방법

다음은 실제 검증 조건과 결과 경로를 재현하는 **일반 SSH 터미널용 명령**이다. 프로젝트 루트에서 기존 가상환경을 사용한다. 이번 문서 갱신에서는 실행하지 않았다. 같은 출력 경로로 실행하면 기존 결과를 덮어쓰므로 기록을 보존하려면 다른 `--output`을 지정한다.

```bash
# 인자 확인: 모델 로드 및 추론 없음
.venv/bin/python -B src/yolo/inference.py --help

# GPU: YOLO26n, bus.jpg, CUDA GPU 0, FP32, Batch Size=1
.venv/bin/python -B src/yolo/inference.py \
  --model models/yolo26n.pt \
  --source .cache/samples/bus.jpg \
  --device 0 --imgsz 640 --conf 0.25 \
  --output .cache/runs/yolo26n_device_check_gpu

# CPU: 같은 모델·이미지·정밀도·입력 크기·임계값·배치 크기
.venv/bin/python -B src/yolo/inference.py \
  --model models/yolo26n.pt \
  --source .cache/samples/bus.jpg \
  --device cpu --imgsz 640 --conf 0.25 \
  --output .cache/runs/yolo26n_device_check_cpu

# 기존 결과 확인: 추론 없음
.venv/bin/python -B -m json.tool .cache/runs/yolo26n_device_check_gpu/detections.json
.venv/bin/python -B -m json.tool .cache/runs/yolo26n_device_check_cpu/detections.json
```

FP32와 Batch Size=1은 코드의 `quantize=32`, `batch=1`로 고정되어 있다. JSON의 `device_requested`와 `device`로 요청·실제 장치를 구분한다.

## 이번 작업의 검증

- 기존 GPU·CPU `detections.json`을 표준 라이브러리로 읽어 실제 장치, 공통 입력·설정, 탐지 클래스·개수, 단계별 시간과 비교 수치를 대조했다. 모델을 로드하거나 추론을 실행하지 않았다.
- 두 출력 디렉터리에서 `annotated.jpg`와 `detections.json`의 존재를 확인했다. 이미지 저장 성공 및 `half` Deprecated 경고 미발생은 사용자의 실제 실행 확인 기록이며, JSON만으로 경고 여부나 이미지의 시각적 정확성을 판정하지 않는다.
- `git diff --check`를 통과했다. README와 이 문서만 변경했으며 추론 코드·실행 환경·기존 결과 파일을 변경하지 않았다. 반복 벤치마크 코드는 작성하지 않았다.
- 기존 코드 검증에서는 Python 문법·`--help`, 프로젝트 루트 기준 경로 해석, Git 제외 규칙, 장치 기록 대역 검사를 통과했다. 이는 아래 실제 GPU·CPU 실행 기록과 별도의 검증이다.

## 실제 CLI Smoke Test 결과

아래는 사용자가 제공한 일반 SSH 터미널의 단일 CLI 실행 기록이며 이번에 재실행한 값이 아니다. 정확한 전체 명령과 실행 시각은 제공되지 않았다.

| 항목 | 확인된 결과 |
| --- | --- |
| Ultralytics / Python / torch | 8.4.244 / 3.10.12 / 2.8.0 |
| 장치 | CUDA:0 (Orin, 7620MiB) |
| 모델 요약 | YOLO26n summary (fused) |
| 레이어 / 파라미터 | 120 layers / 2,408,932 parameters |
| gradients / GFLOPs | 0 gradients / 5.5 GFLOPs |
| 원본 이미지 | 810×1080 (W×H) |
| 실제 입력 Tensor | (1, 3, 640, 480) |
| 탐지 | 4 persons, 1 bus |
| 전처리 | 39.9 ms |
| 추론 | 28.6 ms |
| 후처리 | 23.1 ms |
| 단계별 시간 합계 | 91.6 ms |

실제 CLI 결과 이미지 경로는 `runs/detect/.cache/runs/yolo26n_gpu_smoke/bus.jpg`다. CLI 검증 기록이며 아래 Python 측정값과 혼합하지 않는다.

## 실제 Python GPU·CPU 실행 결과

사용자가 실제 실행·저장 성공과 경고 해소를 확인한 기록이다. 이번 작업에서는 아래 경로의 기존 JSON을 읽어 수치를 대조했다. 동일한 YOLO26n 모델과 `bus.jpg`(810×1080, W×H), PyTorch 2.8.0, Ultralytics 8.4.244, FP32, `imgsz=640`, `conf=0.25`, Batch Size=1 조건이다. 각 장치의 단일 실행이며 반복 벤치마크가 아니다.

| 항목 | GPU | CPU |
| --- | --- | --- |
| 요청 장치 (`device_requested`) | `0` | `cpu` |
| 실제 추론 장치 (`device`) | `cuda:0` | `cpu` |
| 탐지 결과 | Person 4개, Bus 1개 | Person 4개, Bus 1개 |
| 전처리 | 28.433 ms | 7.885 ms |
| 추론 | 28.379 ms | 339.445 ms |
| 후처리 | 17.766 ms | 3.285 ms |
| 표시값 기준 단계별 시간 합계 | 74.578 ms | 350.615 ms |
| Inference-only FPS 환산 | 약 35.24 | 약 2.95 |
| 이미지·JSON 저장 | 성공 | 성공 |
| `half` Deprecated 경고 | 미발생 | 미발생 |

표의 시간은 소수 셋째 자리까지 표시했으며 합계는 **표시된 단계별 시간의 합**이다. CPU JSON 원시값의 합은 350.615608 ms로, 합산 후 반올림하면 350.616 ms가 된다. GPU 원시값 합은 74.577839 ms다. 표의 FPS와 아래 Speedup은 표시값이 아닌 JSON 원시값으로 계산했다.

| 비교 항목 | 계산 기준 | 결과 |
| --- | --- | --- |
| GPU Inference Speedup | CPU 추론 시간 / GPU 추론 시간 | 약 11.96배 |
| 단계별 합산 기준 Speedup | CPU 단계별 원시값 합 / GPU 단계별 원시값 합 | 약 4.70배 |
| 최대 Confidence 절대 차이 | 대응 객체의 Confidence 차이 중 최대 | 약 0.000115 |
| 최대 Bounding Box 좌표 절대 차이 | 대응 객체의 `xyxy` 좌표 차이 중 최대 | 약 0.041 pixel |

출력 경로는 다음과 같으며 각각 `annotated.jpg`와 `detections.json`을 포함한다. 결과는 Git에서 제외한다.

- GPU: `.cache/runs/yolo26n_device_check_gpu/`
- CPU: `.cache/runs/yolo26n_device_check_cpu/`

## 결과 분석 및 트러블슈팅

### Python 실행 결과와 장치 기록 오류

이전 Python 실행은 요청 장치가 `"0"`인데 JSON에 `"cpu"`가 기록되었다. 당시 탐지는 Person 4개·Bus 1개, 전처리·추론·후처리는 30.572 / 28.354 / 22.162 ms였고 이미지·JSON 저장은 성공했다. 이 값은 수정 후 비교표와 별도의 과거 기록이다.

설치된 8.4.244의 `BasePredictor.setup_model()`은 전달받은 모델을 `deepcopy()`한 뒤 추론 백엔드를 생성한다. 원본 `model.device`는 원본 `self.model` 파라미터의 장치를 반환하므로 CPU를 가리킬 수 있으며 추론용 복제본의 장치와 다를 수 있다. 기존 코드는 이 원본 장치를 기록했다. `Results.cpu()`는 결과 객체의 Tensor만 CPU로 이동하며 원본 모델이나 추론용 모델을 이동시키지 않는다. 따라서 결과 Tensor의 CPU 이동이 모델을 CPU로 바꾼 문제가 아니다.

수정된 코드는 결과 Tensor를 CPU로 이동하기 전에 `model.predictor.device`를 기록한다. 해당 버전은 이 값을 추론 백엔드의 `self.model.device`에서 설정한다. 요청한 장치와 다르면 결과 저장 전에 오류로 종료한다. 수정 후 실제 실행의 JSON에서 GPU는 `device_requested="0"`, `device="cuda:0"`, CPU는 두 항목 모두 `"cpu"`임을 확인했다. 이는 수정된 실행의 실제 추론 장치 확인이며, 과거 잘못 기록된 실행의 장치를 소급하여 입증하는 것은 아니다. 추론 시간의 유사성만으로 GPU 실행을 판정하지 않는다.

기존 `half=False`는 FP32 의도였지만, 설치 버전의 설정 처리가 `half` 자체를 deprecated 옵션으로 취급하여 경고를 발생시켰다. 현재 지원하는 통합 정밀도 설정 `quantize=32`로 FP32를 명시했고 원본 모델에도 `float()`를 적용한다. 여기서 32는 FP32 설정이며 저정밀도 양자화를 수행했다는 뜻이 아니다. Predictor는 `quantize == 16`일 때 FP16을 활성화한다. 수정 후 사용자가 실제 GPU·CPU 실행 모두에서 `half` Deprecated 경고 미발생을 확인했다.

### CPU와 GPU의 수치 차이

두 JSON의 탐지 클래스·개수와 나열 순서는 같고 박스 위치도 대응한다. 이 순서로 5개 객체를 짝지어 비교했으며, 일반적인 객체 매칭 알고리즘이나 데이터셋 정확도 평가는 수행하지 않았다. 최대 Confidence 절대 차이는 0.00011485815048217773, 최대 `xyxy` 좌표 절대 차이는 0.040618896484375 pixel이다.

동일한 FP32 설정도 CPU·GPU의 연산 커널, 연산 순서와 부동소수점 반올림 차이로 비트 단위 동일성을 보장하지 않는다. 이런 차이가 이번 미세한 차이에 기여했을 가능성이 있으나 개별 연산 원인은 추적하지 않았다. 이번 이미지에서 탐지 결과가 대응한다는 사실만으로 다른 입력의 결과나 모델 정확도가 동일하다고 일반화하지 않는다.

### GPU 전처리·후처리 시간의 해석

이번 단일 실행에서는 GPU의 전처리·후처리 시간이 CPU보다 길었다. GPU 경로의 입력 Tensor 장치 전송·형식 변환, CUDA 커널 실행 및 동기화 비용, 최초 실행의 초기화·캐시 상태 등이 영향을 주었을 가능성이 있다. 배치 1의 작은 작업에서는 이러한 고정 비용의 비중이 클 수 있다. Jetson의 공유 메모리 구조에서도 장치 간 Tensor 처리에 드는 비용이 없다고 가정하지 않는다.

정확한 원인은 아직 프로파일링하지 않았다. 각 가능성의 기여도, 실제 전송·연산 위치, 최초 실행 효과를 이번 시간만으로 분리할 수 없으며, 특정 항목을 원인으로 단정하지 않는다. 관측된 전처리·후처리 시간 차이 때문에 추론만의 Speedup(약 11.96배)보다 단계별 합산 Speedup(약 4.70배)이 작다.

### 단일 실행 시간의 해석

단계별 시간은 `Results.speed`의 이미지당 측정값이다. **단계별 시간 합계는 실제 End-to-End Latency가 아니다.** 모델 로드, 이미지 읽기, 최초 준비·워밍업, 결과의 CPU 이동·직렬화, 시각화와 파일 저장 등을 포함한 전체 경과 시간을 측정하지 않았다.

**FPS는 단일 추론 시간에 `1000 / inference_ms`를 적용한 환산 수치이며 실제 영상 처리 FPS가 아니다.** GPU 약 35.24, CPU 약 2.95는 반복 처리량이나 안정적인 프레임 속도를 입증하지 않는다. 워밍업 조건과 반복 횟수, 전력·클럭·온도·백그라운드 부하를 통제하거나 기록한 비교가 아니므로 일반적인 장치 성능으로 확대 해석하지 않는다.

### CLI 중첩 저장 경로

상대 `project` 경로를 넘긴 CLI에서 `runs/detect/` 아래에 `.cache/runs/...`가 중첩되었다. 현재 설치 버전의 `get_save_dir()`는 상대 project를 기본 runs 디렉터리와 task 아래에 결합한다.

Python 코드에서는 프로젝트 내부의 출력 경로를 먼저 절대 경로로 정규화한다. API에도 절대 `project`와 디렉터리 이름을 전달하며, 실제 이미지·JSON은 정규화한 경로에 직접 저장한다. 수정 후 GPU·CPU 결과는 위에 기록한 지정 경로에 저장되었다. 기존 CLI 결과는 이동하거나 삭제하지 않았다.

### 샌드박스의 GPU 접근 제한

기존 [CUDA 실험 기록](cuda_basics.md)에서 샌드박스의 `/dev/nvmap` 접근 문제와 일반 SSH 터미널의 GPU 성공 결과가 구분되어 있다. 샌드박스에서의 GPU 접근 오류를 정상 `.venv`의 패키지 오류로 판단하여 재설치하지 않는다. 이번 문서 갱신은 기존 결과 읽기와 문서 검사만 수행했다.

## 현재 실험의 한계

- 수정된 Python 코드의 실제 GPU·CPU 추론, 장치 기록, 이미지·JSON 저장 및 경고 해소는 사용자 확인 완료다. 이번 작업에서 JSON 수치를 대조했으나 이미지의 시각적 내용이나 원본 실행 로그는 별도로 검증하지 않았다.
- 단일 이미지·장치별 단일 실행이다. 정답 주석을 이용한 정확도 평가, 반복·워밍업 조건 통제, 실제 End-to-End 측정, 자원 사용량 및 전처리·후처리 프로파일링은 미완료다.
- Lab 04-C의 CPU/GPU 반복 벤치마크는 미완료이며 코드를 아직 작성하지 않았다. 평균·분산·백분위 지연 시간과 지속 처리량은 확인하지 않았다.
- `imgsz` 설정과 실제 Tensor 크기는 구분해야 하며 JSON에는 설정값만 기록한다.
- 사용자 지정 `.pt` 모델은 현재 YOLO26n과 호환되는 객체 탐지 모델을 전제로 한다. 임의 모델·비영문 라벨·다른 체크포인트의 동작은 미검증이다.
- 결과는 고정 파일명으로 덮어쓴다. 실행을 보존하려면 다른 `--output` 경로를 지정해야 한다.

## 참고 자료

- [Lab 04-A: 환경 구성](pytorch_yolo_setup.md)
- [Python 파이프라인 소스](../src/yolo/inference.py)
- 실제 결과 JSON: `.cache/runs/yolo26n_device_check_gpu/detections.json`, `.cache/runs/yolo26n_device_check_cpu/detections.json` (로컬 보관, Git 제외)
- 로컬 API 확인 대상: `.venv/lib/python3.10/site-packages/ultralytics/engine/results.py`, `engine/model.py`, `engine/predictor.py`, `cfg/__init__.py`, `nn/autobackend.py`
