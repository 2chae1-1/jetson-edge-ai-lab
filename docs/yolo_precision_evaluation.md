# Lab 04-D. YOLO26n COCO Precision Policy 정확도 비교

**상태 · Completed (고정 표본 500장)**

## 실험 목적 및 배경

Jetson에서 동일한 YOLO26n 체크포인트로 COCO val2017 객체 탐지 정확도를 측정하고 IEEE FP32와 cuDNN Convolution TF32 허용 정책의 차이를 비교한다. 기존 [단일 이미지 벤치마크](yolo_benchmark.md)에서는 Raw Output과 탐지 박스를 비교했다. 이번 실험은 정답 Annotation을 이용해 Precision-Recall 관계와 AP를 계산한다. COCO val2017의 고정 표본 500장(seed=0)에 대해 두 정책의 실제 GPU 평가를 완료했다.

기본 데이터셋은 COCO val2017 5,000장이다. COCO128은 train2017의 첫 128장으로 구성되어 학습 데이터와 중복될 수 있으므로 정확도 평가 대상에서 제외한다. [Ultralytics COCO128 설명](https://docs.ultralytics.com/datasets/detect/coco128/)

## 실험 환경 및 설치 코드 확인

실험 준비 당시 프로젝트의 `.venv` 패키지 메타데이터에서 다음 버전을 확인했다. 성공한 평가의 정책별 `summary.json`에서도 PyTorch, torchvision, Ultralytics, NumPy 및 OpenCV 버전을 대조했다.

| 패키지 | 설치 버전 |
| --- | --- |
| PyTorch | 2.8.0 |
| torchvision | 0.23.0 |
| ultralytics-opencv-headless | 8.4.244 |
| numpy | 1.26.4 |
| opencv-python-headless | 4.11.0.86 |
| faster-coco-eval / pycocotools | 미설치 |

`models/yolo26n.pt` 로컬 파일이 존재하며 기존 실험에서 Jetson Orin의 CUDA FP32 실행을 기록했다. 실험 준비 단계에서는 패키지 소스와 기존 결과 문서만 읽었다. 이후 실제 평가의 `summary.json`에서 두 정책 모두 장치 `cuda:0`(Orin), CUDA 12.6 및 cuDNN 9.3.0을 확인했다. 이번 문서 갱신은 기존 원본 기록을 읽어 대조했다.

설치된 `.venv/lib/python3.10/site-packages/ultralytics/` 소스에서 확인한 Validation 호출 경로는 다음과 같다.

| 파일 및 함수 | 확인 내용 |
| --- | --- |
| `engine/model.py`의 `Model.val()` | 기본 `rect=True`를 요청 인자로 재정의할 수 있으며 `DetectionValidator`를 생성하고 native 모델을 전달한다. 반환값은 `validator.metrics`다. |
| `engine/validator.py`의 `BaseValidator.__call__()` | 독립 Validation은 `get_model()`에서 모델을 복제하고 AutoBackend, 데이터 확인, DataLoader, eval 및 Warm-up 순으로 준비한다. 이후 `on_val_start`, `init_metrics`, 배치 전처리·forward·후처리·정답 매칭을 실행한다. |
| `nn/autobackend.py`, `nn/backends/pytorch.py` | `select_device()` 후 native 모델 fusion, CUDA 이동, `fp16`에 따른 dtype 변환을 수행한다. Warm-up은 CUDA PyTorch에서 더미 입력 forward 1회와 NMS를 실행한다. Fusion의 모델 정보 출력에서 FLOPs용 THOP forward가 수행될 수 있다. |
| `utils/torch_utils.py`의 `select_device()`, `autocast()` | GPU 선택 분기는 CUDA 장치를 지정하며 CPU/MPS 분기의 스레드 수 변경과 구별된다. 독립 Validation의 forward는 AMP가 비활성화된다. |
| `models/yolo/detect/val.py` | `quantize==16`일 때만 half 입력을 사용하며 그 외에는 FP32로 변환하고 255로 나눈다. 기본 검증 Confidence는 0.001, NMS IoU는 0.7, AP matching IoU는 0.50~0.95(0.05 간격)다. |
| `utils/nms.py` | 일반 검출 출력의 클래스별 NMS와 end-to-end 출력의 Confidence 필터링 분기가 있다. |
| `DetectionValidator.init_metrics()`, `_coco_stats()`, `get_stats()` | COCO 경로가 `val2017.txt`로 종료되고 `annotations/instances_val2017.json`이 있으면 원본 JSON에서 crowd 및 클래스 정보를 얻어 COCO 방식으로 매칭한다. 내부 AP는 `DetMetrics`에서 집계된다. |
| `DetectionValidator.eval_json()`, `coco_evaluate()` | `faster-coco-eval`을 요구하고 실패하면 경고와 함께 내부 지표를 반환하는 경로다. `Model.val()`은 Validator의 최종 반환 dict와 별개로 `validator.metrics` 객체를 반환한다. |

위 Validation 경로와 설치된 Ultralytics Python 소스 전체에서 `fp32_precision`, `allow_tf32`, `set_float32_matmul_precision`의 직접 변경 코드를 발견하지 못했다. 라이브러리 호출 중 정책이 달라지는지는 실제 실행에서 검사하며, 성공한 평가에서는 정책별 Getter가 요청값과 일치했다. 코드의 `half=False`는 이 버전에서 deprecated 인자이며 `quantize=32`를 명시한다. AutoBackend가 FP32를 선택하면 Validator의 실제 `quantize`는 `None`으로 기록된다.

## 구현 및 실험 조건

[평가 진입점](../src/yolo/evaluate_precision.py)은 `compare_precision.py`의 `set_policy()` 및 `verify_model()`과 `benchmark.py`의 `verify_runtime_settings()`를 재사용한다. 설치 버전 8.4.244의 Validator 구조를 기준으로 구현했다.

| 조건 | 공통 설정 |
| --- | --- |
| 가중치 | `models/yolo26n.pt`의 공통 로컬 복사본 |
| 실행 | IEEE → cuDNN Conv TF32 허용 순서, 각각 독립 Python 프로세스 |
| 장치 | CUDA GPU 0 (기본), CPU 대체 없음 |
| Precision | FP32, `half=False`, `quantize=32`, AMP 비활성화 |
| 크기·배치 | `imgsz=640`, `batch=1`, `rect=False` (정사각형 LetterBox) |
| 입력·전처리 | Ultralytics Validation Loader, 정규화 FP32, `augment=False`, `tile=False` |
| 후처리 | `conf=0.001`, `iou=0.7`, `max_det=300`, `nms=True`, `agnostic_nms=False`, 전체 80개 클래스, multi-label NMS |
| COCO 평가 | 동일 클래스 매칭, IoU 0.50~0.95 10개, COCO 원본 JSON의 crowd 처리와 클래스별 최대 100개 검출 제한 |
| 스레드·Loader | Intra-op 5, Inter-op 6, workers 0, shuffle=False, 이미지 RAM/Disk 캐시 비활성화 |
| 기타 | `compile=False`, channels-last 비활성화, cuDNN benchmark/deterministic 비활성화, Torch seed 0 |

사용자가 선택할 수 있는 고정 표본은 전체 JSON의 이미지 ID를 정렬한 뒤 Python `random.Random(seed).sample()`을 이용한다. 표본도 ID 오름차순으로 평가한다. 기본 seed는 0이며 `--limit 500`이 500장 예시다. 평가 이미지가 일부만 확보되어 있어도 동일한 전체 Annotation을 이용해 표본을 결정하므로 두 정책 간 목록과 실행 순서가 같다.

각 비교 실행에서는 새 결과 경로에 이미지 및 원본 Annotation과 가중치를 한 번 복사한다. COCO의 클래스 ID를 YOLO의 0~79 인덱스로 변환해 Loader에 필요한 정규화 박스 텍스트를 생성한다. crowd 제외 및 경계 클리핑은 Loader용 라벨에 적용한다. 내부 COCO 매칭과 선택적인 공식 API 평가는 변경 없이 복사한 원본 Annotation을 사용한다. 데이터 YAML은 다운로드 항목이 없는 로컬 파일이며, `YOLO_OFFLINE=true`, `YOLO_AUTOINSTALL=false`를 적용한다. 모델 및 선택 이미지 전체의 존재를 확인하고, 파일 누락 시 자동 다운로드 없이 종료한다. 데이터 캐시와 설정 파일은 새 실행 디렉터리 안에 생성한다.

정책은 Validator 생성 전부터 적용한다. 모델 로드 후, Validator 초기화 후, Backend 준비 전, Loader 생성 후 Warm-up 전, Warm-up 후와 평가 종료 시 Getter를 검사한다. Loader 생성 후 native PyTorch 모델에 pre-hook을 설치해 Warm-up 1회 및 평가의 모든 forward마다 5개 정책 Getter와 FP32 CUDA Tensor, `(1, 3, 640, 640)` shape, eval 모드 및 AMP 비활성화를 검사한다. 정책 불일치나 NMS 우회, 이미지 누락·순서 불일치가 관찰되면 평가 결과를 비교하지 않는다.

두 정책의 가중치 파일, 원본 Annotation, 전체 선택 이미지 해시를 검사하고 실제 CUDA 모델 파라미터·버퍼 해시와 전처리된 uint8 배치 바이트 해시도 일치해야 비교 JSON을 저장한다. 매 배치에서 이미지 파일명과 순서를 확인하고 Validator `seen` 및 forward 수를 실제 평가 수로 기록한다.

## 평가 지표 및 결과 경로

- `metrics.mAP50`, `metrics.mAP50-95`는 COCO 원본 Annotation 매칭에 기반한 Ultralytics 내부 AP의 클래스 평균이다. Precision 및 Recall은 IoU 0.5의 평균 F1을 최대화하는 Confidence 지점에서 계산한 클래스 평균이다. AP와 P/R은 0~1 범위이며 차이는 TF32 허용 결과에서 IEEE 결과를 뺀 값이다.
- `--reference`를 명시하고 로컬 `pycocotools`가 이미 설치된 환경에서는 같은 예측 JSON 및 원본 Annotation으로 공식 COCO API `COCOeval` bbox AP도 계산한다. `reference_metrics`에서 확인할 수 있고, `official_coco_api_run`에 기록한다. 실험 준비 당시 선택 의존성이 미설치된 상태에서 이 옵션을 사용하면 GPU 초기화 전에 종료했다. 이번 500장 평가의 `official_coco_api_run`은 `false`이며 공식 API 실측 검증은 남아 있다.
- 전체 5,000장의 `scope`는 `full_5000`이다. 기본 실행의 mAP는 전체 val2017에 대한 Ultralytics 내부 COCO 방식 mAP로 표기한다. 공식 API 계산이 성공한 전체 결과는 COCO val2017 공식 API 기준 AP로 보고할 수 있다. 일부 표본은 `fixed_subset`으로 기록하며 공식 API를 사용하더라도 고정 표본 AP로 표기한다. 표본의 클래스 분포와 난이도는 전체 데이터와 달라질 수 있다.

```text
.cache/benchmarks/yolo26n_coco_precision/val_<UTC>/
├── manifest.json                 # 선택 ID, 개수, 이미지/가중치/Annotation SHA-256
├── model.pt
├── coco/                         # 복사한 데이터, Loader 라벨 및 manifest 목록
├── ieee/
│   ├── summary.json              # 정책, FP32 검증, P/R, AP, 장치, 속도 및 평가 조건
│   ├── predictions.json          # COCO 형식 검출 결과
│   └── cache/
├── cudnn-conv-tf32/
│   ├── summary.json
│   ├── predictions.json
│   └── cache/
└── comparison.json               # 두 정책 지표 및 차이, 공통 조건 확인 후 저장
```

결과 디렉터리와 각 정책별 요약은 기존 파일을 덮어쓰지 않는다. 중단 시 해당 실행의 일부 산출물이 남을 수 있으며 두 정책이 성공해야 최종 비교 JSON이 기록된다. `.cache/`와 `data/`는 Git에서 제외된다.

## 실제 평가 결과

성공한 실행의 원본 경로는 `.cache/benchmarks/yolo26n_coco_precision/val_20261218_022951_176151/`이다. 2026-12-18 02:29 UTC에 IEEE, 02:30 UTC에 cuDNN Conv TF32 허용 정책의 평가 프로세스가 각각 시작됐다. `manifest.json`, 두 정책의 `summary.json`과 `predictions.json`, `comparison.json`이 남아 있다.

### 실제 실험 조건 검증

- `manifest.json`의 `dataset=COCO val2017`, `scope=fixed_subset`, `selection_seed=0`, `image_count=500`, 선택 ID 및 이미지 해시 500개를 확인했다.
- 두 `summary.json`의 실제 장치는 `cuda:0`이고 `actual_half=false`, `actual_quantize=null`, 모델의 FP32 파라미터와 CUDA 장치 검증 결과가 기록됐다. 실제 설정은 `batch=1`, `imgsz=640`, `rect=false`, `conf=0.001`, `iou=0.7`, `max_det=300`, 외부 multi-label NMS, 스레드 5/6이다.
- 양쪽 모두 Warm-up Forward 1회와 평가 Forward 500회, 평가 이미지 500장이 기록됐다. 모델 로드, Validator 초기화, Backend 준비, Warm-up 및 평가 구간의 정책 Getter가 요청값과 일치했다. TF32 허용 정책은 `cudnn.conv`만 `tf32`였다.
- 정책별 모델·Annotation 및 실제 CUDA 모델 파라미터·버퍼 해시, 전처리된 uint8 배치 해시가 일치한다. 공통 가중치, 입력 표본 및 전처리 조건에서 비교했다.
- 지표는 `Ultralytics DetectionValidator COCO annotation matching and DetMetrics`로 계산했다. `official_coco_api_run=false`이다.

### 정확도 수치

아래 표는 성공한 `comparison.json`의 원래 정밀도 값이며, 정책별 `summary.json`의 `metrics`와 일치한다. 차이는 `delta_tf32_minus_ieee`에 기록된 TF32 허용 − IEEE 값이다.

| 지표 (0~1) | IEEE FP32 | cuDNN Conv TF32 허용 | 차이 |
| --- | ---: | ---: | ---: |
| Precision | 0.6786784588818666 | 0.6785755304065832 | -0.00010292847528337035 |
| Recall | 0.5061959004529101 | 0.5061147121537661 | -8.118829914394166e-05 |
| mAP50 | 0.5743631165573708 | 0.5742889488408187 | -7.41677165521093e-05 |
| mAP50-95 | 0.4179273757096047 | 0.41769404345649624 | -0.00023333225310845362 |

mAP50-95 차이는 `-0.00023333225310845362 × 100`으로 환산해 **-0.0233332253 percentage points**(퍼센트포인트, 소수점 이하 10자리 반올림)다. mAP50의 차이는 약 -0.0074167717 percentage points다. 두 지표 모두 이번 표본에서 TF32 허용 정책의 값이 소폭 낮았다.

## 결과 분석

[Lab 04-C 커널 추적](yolo_benchmark.md#tf32-커널-추적)에서 별도 모델 Forward의 실제 TF32 연산을 확인했다. 이번 COCO 평가에서는 FP32 CUDA 모델과 정책 Getter를 실행 중 검증했고, 동일한 표본의 정답을 기준으로 두 정책의 mAP 차이를 관측했다. COCO 500장 평가 자체의 커널 추적은 수행하지 않았다. 이전 단일 이미지의 Raw Output 오차와 최종 탐지의 대응 결과에 더해 정답 기반 정확도 수치를 확보했다.

정책별 평가를 고정 순서로 한 번씩 진행했으므로 차이의 실행 간 변동성이나 통계적 유의성을 확인하지 못했다. 열 상태, 실행 순서, 비결정적 CUDA 연산의 영향을 분리할 수 없으며 일반적인 정확도 동등성을 주장하지 않는다.

## 트러블슈팅 및 준비 검증 기록

### 이미지 손상으로 중단된 실행과 재다운로드 후 성공한 실행

- 최초 실행 `.cache/benchmarks/yolo26n_coco_precision/val_20261218_022803_571069/`은 손상 이미지 때문에 중단됐다. 해당 경로에 `manifest.json`은 남아 있으나 `comparison.json`과 두 정책의 `summary.json`은 없다.
- 손상 이미지를 재다운로드한 뒤 새 경로 `val_20261218_022951_176151/`에서 다시 실행하여 두 정책의 평가와 비교 JSON 생성에 성공했다.
- 두 manifest의 모델·Annotation 해시, 선택 seed·이미지 ID 목록은 동일하다. 500장 중 `000000200152.jpg`의 해시 한 개만 달랐다. 보존된 실패 실행의 복사본은 13,812 bytes이며 JPEG 종료 마커(`FF D9`)가 없고, 성공 실행의 복사본은 80,967 bytes이며 종료 마커가 있다. 이 차이와 위 실행 경로 및 결과 파일의 유무를 대조했다. 중단 당시 터미널 오류 전문은 확보되지 않았다.

### 평가 준비 단계의 검증

- Python AST 문법 검사 및 `--help` 정상 출력, `--limit 0` 오류 확인.
- 가상 5,000개 이미지 메타데이터로 전체/고정 표본 선택 및 재현성 확인. 가상 파일을 사용해 이미지 누락 중단, Loader 레이블 좌표 변환, crowd 제외, 공통 파일 해시와 원본 Annotation 복사 검증을 완료했다. 임시 파일은 검증 후 제거했다.
- 준비 당시 로컬 `instances_val2017.json`이 없어 기본 명령은 명확한 경로를 안내하고 중단했다. `--reference`도 `pycocotools` 미설치로 중단했다. 모든 준비 검증은 GPU 및 Ultralytics import 없이 완료했다. 이후 원본 Annotation과 고정 표본을 확보해 위 실제 평가에 사용했다.
- 입력 크기나 CUDA 장치, dtype, 스레드 수 및 정책 Getter가 달라지면 실행을 중단한다. `summary.json` 및 `comparison.json`은 각각의 성공 조건을 통과한 경우에만 생성된다.

## 한계

- 실제 평가 범위는 COCO val2017 고정 표본 500장(seed=0)이다. 전체 5,000장의 정확도와 다른 표본의 결과는 미확인이다.
- 공식 COCO API는 실행하지 않았으며 내부 AP와 공식 API의 일치 여부는 검증하지 않았다.
- 정책별 1회 실행으로 통계적 유의성 및 일반적인 동등성을 판단할 수 없다. COCO 평가 중 실제 TF32 커널별 연산 수는 미측정이며 별도 단일 이미지 커널 추적의 범위를 참고한다.
- 다른 Ultralytics 버전에서의 Validator 호환성은 미검증이다. 버전이 다르면 설치 소스의 Validator 경로부터 다시 확인해야 한다.

## 재현 방법

### 데이터 확보 방법 및 예상 자원 (실험 준비 당시 추정)

COCO 공식 다운로드 페이지에서 val2017 이미지 ZIP 약 1 GB, train/val Annotation ZIP 약 241 MB로 안내한다. Annotation은 ZIP에서 `annotations/instances_val2017.json`만 추출한다. 개별 이미지만 확보하는 경우 COCO 원본 JSON의 `coco_url`에 해당하는 `/val2017/<file_name>` 경로에서 받을 수 있다. [COCO 공식 다운로드 목록](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm), [COCO JSON 예시](https://docs.aws.amazon.com/rekognition/latest/customlabels-dg/md-coco-overview.html)

| 항목 | 전체 5,000장 | 고정 일부 500장 (seed=0 예시) |
| --- | ---: | ---: |
| 이미지 다운로드 | 약 1 GB | 약 100 MB(평균 크기로 추정) |
| Annotation ZIP 다운로드 | 약 241 MB | 약 241 MB |
| 합계 다운로드 | 약 1.24 GB | 약 341 MB |
| 데이터 ZIP 보존, 원본 추출 및 평가용 복사본·두 정책 결과 포함 권장 여유 공간 | 약 4 GB | 약 1 GB |
| 정책당 예상 평가 시간 | 약 5~13분 + 초기화 | 약 30~75초 + 초기화 |
| 두 정책 예상 평가 시간 | 약 10~25분 + 준비·초기화 | 약 1~2.5분 + 준비·초기화 |

표의 수치는 실험 준비 단계의 추정치다. 압축 해제한 원본 이미지, 공통 평가용 이미지 복사본, 약 수십 MB의 원본 JSON 복사본, Loader 라벨, 캐시 및 예측 JSON을 포함해 여유 공간을 산정했다. 전체 Annotation ZIP의 모든 학습 JSON을 해제하면 추가 공간이 필요하다. 다운로드는 예를 들어 유효 전송속도 20 Mbps에서 전체 약 8분, 일부 약 2~3분 이상이며 개별 URL 요청과 서버 응답 지연은 별도다. 기존 단일 이미지 벤치마크 평균 37~39 ms/image를 근거로 데이터셋 이미지 읽기, 저 Confidence 후보 NMS, CPU 정답 매칭, 입력 SHA-256까지 포함해 60~150 ms/image로 가정한 실행 시간이다. 실제 측정값은 아니다. 공식 API 선택 실행 시간은 별도로 추가된다. 실험 준비 당시 프로젝트 파일시스템의 `df -h .`에서 약 27 GiB 여유 공간을 확인했다.

### 데이터가 없는 환경의 다운로드 명령 (별도 승인 후)

아래는 재현을 위한 명령이다. 실험 준비 당시에는 실행하지 않았다. 이후 500장 평가에 사용할 데이터가 확보됐다. 모든 데이터를 프로젝트 내부에 저장한다.

```bash
# 공통 Annotation
mkdir -p data/coco
wget -nc -P data/coco http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -n data/coco/annotations_trainval2017.zip annotations/instances_val2017.json -d data/coco

# 전체 5000장 확보
wget -nc -P data/coco http://images.cocodataset.org/zips/val2017.zip
unzip -n data/coco/val2017.zip -d data/coco
```

500장만 확보할 때에는 공통 Annotation 이후 아래 명령을 사용한다. 전체 이미지 ZIP 다운로드 없이 같은 표본 목록의 파일만 받는다.

```bash
mkdir -p data/coco/val2017
.venv/bin/python -B src/yolo/evaluate_precision.py --limit 500 --seed 0 --list-images > data/coco/val500_seed0.txt
while IFS= read -r image_name; do
  wget -nc -P data/coco/val2017 "http://images.cocodataset.org/val2017/$image_name" || break
done < data/coco/val500_seed0.txt
```

`--list-images`는 표준 라이브러리로 파일명만 출력한다. 실험 준비 단계에서는 실제 다운로드 URL의 웹 서버 응답 및 파일 무결성을 확인하지 않았다. 데이터 확보 후 파일 손상 및 누락을 검사한다.

### GPU 평가 재현 명령

성공한 `comparison.json`에 기록된 명령은 `.venv/bin/python src/yolo/evaluate_precision.py --device 0 --limit 500 --seed 0`이다. 새 평가 실행은 별도의 결과 경로를 생성한다. 아래 명령은 재현 예시이며 이번 문서 갱신에서는 실행하지 않았다.

```bash
# 전체 5,000장, 두 정책 연속 실행
.venv/bin/python -B src/yolo/evaluate_precision.py --device 0

# 고정 500장, 동일 seed
.venv/bin/python -B src/yolo/evaluate_precision.py --device 0 --limit 500 --seed 0

# 공식 COCO API 점수가 필요하고 pycocotools가 로컬에 설치된 경우
.venv/bin/python -B src/yolo/evaluate_precision.py --device 0 --reference
```

### 기존 정확도 결과 확인

```bash
python3 -B -m json.tool .cache/benchmarks/yolo26n_coco_precision/val_20261218_022951_176151/comparison.json
```

## 참고 자료

- [COCO 공식 데이터 배포 목록](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm)
- [COCO 공식 평가 API 소스](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- [Ultralytics COCO128 문서](https://docs.ultralytics.com/datasets/detect/coco128/)
- [기존 실험 기록](yolo_benchmark.md)
