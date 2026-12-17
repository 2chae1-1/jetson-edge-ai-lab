# Lab 04-B: YOLO26n Python 객체 탐지 파이프라인

## 실험 목적

기존 YOLO26n 모델과 테스트 이미지로 단일 이미지 객체 탐지 파이프라인을 구현한다. 탐지 결과를 터미널, Bounding Box를 그린 이미지, JSON으로 확인하고 각 단계의 역할을 이해한다. 반복 벤치마크는 구현하지 않는다.

사용자가 제공한 CLI GPU Smoke Test는 성공했다. [Python 코드](../src/yolo/inference.py)도 탐지 및 이미지·JSON 저장은 확인했지만 실행 장치 기록 오류가 발견되었다. 장치 기록을 수정한 코드의 실제 실행은 아직 미검증이다. 아래 CLI 수치를 Python 코드의 실행 결과로 해석하지 않는다.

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

현재 설치된 Ultralytics 소스의 `engine/results.py`와 `engine/model.py`를 읽어 API를 확인했다. GPU 실행으로 확인한 것은 아니다.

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

다음은 **일반 SSH 터미널에서 사용자가 수행할 검증 명령**이다. 프로젝트 루트에서 기존 가상환경을 사용한다. Codex 샌드박스에서는 GPU 추론을 실행하지 않는다.

```bash
# 인자 확인: 모델 로드 및 추론 없음
.venv/bin/python -B src/yolo/inference.py --help

# 기본값: 기존 YOLO26n 모델과 bus.jpg, CUDA GPU 0, FP32
.venv/bin/python -B src/yolo/inference.py

# 명시적인 사용자 인자 및 CPU 실행 예시
.venv/bin/python -B src/yolo/inference.py \
  --model models/yolo26n.pt \
  --source .cache/samples/bus.jpg \
  --device cpu --imgsz 640 --conf 0.25 \
  --output .cache/runs/yolo26n_python_cpu

# 기본 GPU 실행 후 결과 확인
ls -l .cache/runs/yolo26n_python/annotated.jpg
.venv/bin/python -B -m json.tool .cache/runs/yolo26n_python/detections.json
```

검증 시 JSON의 `device`가 `cuda:0`인지, 이미지와 JSON의 탐지 내용이 대응하는지 확인한다. CPU 예시는 동작 확인용이며 비교 벤치마크가 아니다.

## 이번 작업의 검증

- `ast.parse`를 이용한 Python 문법 검사와 `--help` 실행을 통과했다. 바이트코드 캐시를 만들지 않도록 `-B`를 사용했다.
- 추론 없이 기본 인자를 해석하여 모델·입력·출력이 프로젝트 루트 기준 절대 경로인지 확인했다. 이 과정에서 Ultralytics를 import하지 않았음을 확인했다.
- `git diff --check`가 통과했다. `git check-ignore -v`로 모델, 입력 샘플, Python 출력 이미지·JSON 및 기존 CLI 결과가 제외됨을 확인했다. 기존 `.gitignore`로 충분하여 변경하지 않았다.
- 작업 전후 `.venv` 파일의 크기·수정 시각·모드로 만든 메타데이터 지문과 주요 패키지 버전이 같았다. `.venv/pyvenv.cfg`, 모델 및 테스트 이미지의 SHA-256도 같았다.
- 코드 작성·수정 중 시스템 변경 명령, 패키지 설치, 모델 다운로드 및 실제 CPU·GPU 추론은 실행하지 않았다. 이후 사용자가 확인한 기존 Python 실행의 탐지·저장 결과와 장치 기록 문제는 아래에 별도로 기록한다.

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

실제 CLI 결과 이미지 경로는 `runs/detect/.cache/runs/yolo26n_gpu_smoke/bus.jpg`다. 이 성공 기록은 Python 파이프라인 실행 성공을 의미하지 않는다.

## 결과 분석 및 트러블슈팅

### Python 실행 결과와 장치 기록 오류

사용자가 기존 Python 코드를 실행한 결과는 다음과 같다. 이번 수정 중 재실행한 값은 아니다.

| 항목 | 사용자 확인 결과 |
| --- | --- |
| `device_requested` / 기존 `device` | `"0"` / `"cpu"` |
| 정밀도 설정 | FP32 |
| 탐지 | Person 4개, Bus 1개 |
| 전처리 / 추론 / 후처리 | 30.572 / 28.354 / 22.162 ms |
| 파일 저장 | `annotated.jpg`, `detections.json` 성공 |

설치된 8.4.244의 `BasePredictor.setup_model()`은 전달받은 모델을 `deepcopy()`한 뒤 추론 백엔드를 생성한다. 원본 `model.device`는 `self.model` 파라미터의 장치를 반환하므로 CPU를 가리킬 수 있으며 추론용 복제본의 장치와 다를 수 있다. 기존 코드는 이 원본 장치를 기록했다. `Results.cpu()`는 결과 객체의 Tensor만 CPU로 이동하며 원본 모델이나 추론용 모델을 이동시키지 않는다. 따라서 결과 Tensor의 CPU 이동이 모델을 CPU로 바꾼 문제가 아니다.

추론 백엔드의 장치는 `model.predictor.device`로 확인해야 한다. 해당 버전은 이 값을 `self.model.device`에서 설정하고, PyTorch 백엔드는 그 장치로 추론 모델을 이동시킨다. 기존 JSON의 `cpu` 표시는 실제 추론 장치를 확인한 값이 아니며, CLI 추론 시간 28.6 ms와 Python의 28.354 ms가 비슷하다는 사실만으로도 GPU 실행을 입증할 수 없다. 코드 경로상 원인은 장치 기록 대상의 오류이며, 이전 실행의 실제 장치는 수정 후 일반 SSH 터미널에서 재확인해야 한다.

기존 `half=False` 경고는 설정 처리에서 `half`를 deprecated 옵션으로 취급하기 때문에 발생했다. 현재 설정의 `quantize=32`는 FP32이며 predictor는 `quantize == 16`일 때만 FP16을 활성화한다. 이 설정으로 교체했으며 실제 실행에서 경고가 사라졌는지는 후속 검증 항목이다.

수정 후에는 CPU/GPU 정상 기록과 요청·실제 장치 불일치 오류를 실제 추론 없이 대역으로 검사했다. 수정 전 GPU 기록·불일치 처리 실패를 재현했고 수정 후 5가지 장치 조합과 FP32 인자 검사를 통과했다. 이는 장치 기록 로직 검사이며 GPU 동작 검증이 아니다. Python 문법 검사와 `git diff --check`도 통과했다.

### 단일 실행 시간의 해석

91.6 ms는 제공된 단계별 시간의 합계다. 모델 로드, 이미지 읽기, 최초 준비·워밍업, 결과 시각화 및 파일 저장 등을 포함한 전체 프로그램 실행 시간과 다르다. 단일 CLI Smoke Test 측정값이므로 반복 추론 성능, 안정적인 FPS 또는 실제 End-to-End Latency로 해석하지 않는다. Python 코드도 `Results.speed`만 출력하며 End-to-End 측정을 구현하지 않는다.

### CLI 중첩 저장 경로

상대 `project` 경로를 넘긴 CLI에서 `runs/detect/` 아래에 `.cache/runs/...`가 중첩되었다. 현재 설치 버전의 `get_save_dir()`는 상대 project를 기본 runs 디렉터리와 task 아래에 결합한다.

Python 코드에서는 프로젝트 내부의 출력 경로를 먼저 절대 경로로 정규화한다. API에도 절대 `project`와 디렉터리 이름을 전달하며, 실제 이미지·JSON은 정규화한 경로에 직접 저장한다. 이는 CLI 중첩 저장을 피하기 위한 구현이며 Python 실행으로 해결 결과를 확인한 상태는 아니다. 기존 CLI 결과는 이동하거나 삭제하지 않는다.

### 샌드박스의 GPU 접근 제한

기존 [CUDA 실험 기록](cuda_basics.md)에서 샌드박스의 `/dev/nvmap` 접근 문제와 일반 SSH 터미널의 GPU 성공 결과가 구분되어 있다. 샌드박스에서의 GPU 접근 오류를 정상 `.venv`의 패키지 오류로 판단하여 재설치하지 않는다. 이번 작업은 GPU 추론 없이 문법과 `--help`만 실행 확인한다.

## 현재 실험의 한계

- 기존 Python 실행의 탐지 및 파일 저장은 사용자 확인 완료다. 수정된 코드의 GPU·CPU 실행, 실제 추론 장치 기록, 경고 해소 및 이미지·JSON 내용 대조는 미검증이다.
- 정답 주석을 이용한 정확도 평가, 반복·워밍업 조건 통제, CPU/GPU 성능 비교 및 자원 측정은 하지 않았다.
- `imgsz` 설정과 실제 Tensor 크기는 구분해야 하며 JSON에는 설정값만 기록한다.
- 사용자 지정 `.pt` 모델은 현재 YOLO26n과 호환되는 객체 탐지 모델을 전제로 한다. 임의 모델·비영문 라벨·다른 체크포인트의 동작은 미검증이다.
- 결과는 고정 파일명으로 덮어쓴다. 실행을 보존하려면 다른 `--output` 경로를 지정해야 한다.

## 참고 자료

- [Lab 04-A: 환경 구성](pytorch_yolo_setup.md)
- [Python 파이프라인 소스](../src/yolo/inference.py)
- 로컬 API 확인 대상: `.venv/lib/python3.10/site-packages/ultralytics/engine/results.py`, `engine/model.py`, `cfg/__init__.py`
