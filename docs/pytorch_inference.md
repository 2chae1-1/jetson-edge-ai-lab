# Lab 04-A. PyTorch 및 YOLO26n GPU 추론 환경 구성

**상태 · Completed**

## 실험 목적

Jetson Orin Nano Super의 ARM64 환경에서 JetPack과 호환되는 PyTorch·Torchvision을 설치하고, 프로젝트 단위로 Python 의존성을 관리한다. NumPy 배열을 CUDA Tensor로 전달하고 행렬 곱셈 결과를 검증해 Python 확장 모듈과 GPU 실행 환경이 함께 작동하는지 확인한다. 이후 이 가상환경에서 [YOLO26n CPU·GPU 추론](yolo_inference.md)과 [반복 벤치마크](yolo_benchmark.md)를 완료했다.

## 하드웨어 및 소프트웨어 환경

아래 환경은 일반 SSH 실험 기록과 설치 메타데이터를 바탕으로 정리했다.

| 항목 | 환경 |
| --- | --- |
| 하드웨어 | NVIDIA Jetson Orin Nano Super 8GB |
| OS / 아키텍처 | Ubuntu 22.04.5 LTS / aarch64 |
| JetPack 기반 버전 | 6.2.1 |
| L4T | 36.4.4 |
| CUDA 툴킷 | 12.6.68 |
| TensorRT / cuDNN | 10.3.0 / 9.x (로컬 패키지 9.3.0) |
| Python | 3.10.12 |
| 가상환경 | virtualenv (`.venv`, 시스템 Python 패키지 참조) |
| PyTorch / Torchvision | 2.8.0 / 0.23.0 |
| NumPy | 1.26.4 |
| opencv-python-headless | 4.11.0.86 |
| ultralytics-opencv-headless | 8.4.244 |
| cffi / pycparser | 2.1.1 / 3.11 |
| 모델 | `models/yolo26n.pt` |

PyTorch에서 확인한 CUDA 버전 `12.6`과 툴킷 버전 `12.6.68`은 표시하는 세부 수준이 다르다. TensorRT 추론은 이 실험에서 검증하지 않았다.

## 배경 지식

### Jetson 전용 PyTorch 빌드

Jetson에서는 ARM64 아키텍처뿐 아니라 JetPack의 CUDA·라이브러리 환경과 호환되는 PyTorch 빌드가 필요하다. 버전 번호가 같아도 CPU 전용 또는 다른 플랫폼용 빌드가 GPU 가속을 보장하지 않는다. 이 실험의 설치 출처는 사용자 환경에서 검증된 [Jetson 전용 패키지 인덱스](https://pypi.jetson-ai-lab.io/jp6/cu126)다. 버전 확인만으로 GPU 동작을 판정하지 않고 실제 CUDA 연산 결과를 함께 확인해야 한다.

### 가상환경과 virtualenv

가상환경은 프로젝트의 Python 패키지를 시스템 환경과 분리한다. `python3.10-venv`가 없을 때 표준 `venv` 생성 과정의 ensurepip 문제를 피하기 위해 [Python 3.10용 virtualenv.pyz](https://bootstrap.pypa.io/virtualenv/3.10/virtualenv.pyz)를 사용한다. 시스템 패키지 설치나 sudo는 필요하지 않다. 현재 `.venv/pyvenv.cfg`에도 Python 3.10.12와 시스템 패키지 참조 설정이 기록되어 있다.

`--system-site-packages`는 가상환경에서 시스템의 Python 패키지도 참조하도록 한다. JetPack 제공 패키지를 활용할 수 있지만 호스트 패키지 버전에 영향을 받으므로 완전한 격리는 아니다. 시스템 패키지를 참조할 수 있다는 사실이 CUDA 동작을 자동으로 보장하지는 않는다.

`--no-download`는 가상환경 생성 시 pip 등 초기 도구의 추가 다운로드를 막고, `--no-periodic-update`는 내장 휠의 주기적 갱신을 막는다. 이후 명시적인 pip 설치 단계는 인터넷을 사용한다. `VIRTUALENV_OVERRIDE_APP_DATA`로 virtualenv 저장 위치를 프로젝트 내부로 지정한다. 옵션 의미는 [virtualenv 명령 문서](https://virtualenv.pypa.io/en/stable/reference/cli.html)를 참고한다.

### Headless 패키지

SSH 환경에서 GUI 창을 띄우지 않는 실험이므로 `opencv-python-headless`와 이를 의존성으로 사용하는 `ultralytics-opencv-headless`를 선택한다. GUI 구성 요소 의존성을 줄일 수 있다. OpenCV 배포판들은 `cv2` 이름을 공유하므로 일반·Headless·contrib 배포판을 혼합하지 않는다. 이 패키지 선택이 OpenCV 자체의 CUDA 가속을 의미하지는 않는다. [OpenCV 패키지 설명](https://pypi.org/project/opencv-python-headless/)을 참고한다.

## 구현 방법

관련 파일은 [설치 스크립트](../scripts/setup_yolo_env.sh)와 [의존성 명세](../requirements/yolo-jetson.txt)다. 명세는 검증된 주요 패키지 7개의 버전 고정 목록이며, 모든 전이 의존성·휠 해시·빌드 출처까지 고정한 Lockfile은 아니다.

스크립트의 순서는 다음과 같다.

1. 실행 위치와 관계없이 프로젝트 루트를 찾는다. 기존 `.venv`가 있으면 다운로드나 설치 전에 중단한다. 삭제·덮어쓰기·자동 복구를 하지 않는다.
2. Python 3.10과 aarch64 여부를 확인하고, `.cache/` 아래에 임시 파일·pip 캐시·virtualenv 데이터를 보관한다.
3. `.cache/virtualenv.pyz`가 없을 때만 지정 URL에서 받는다. `--system-site-packages --no-download --no-periodic-update`로 새 `.venv`를 만든다.
4. `torch==2.8.0`, `torchvision==0.23.0`을 Jetson 전용 인덱스에서 먼저 설치한다. 이 단계의 `--ignore-installed --no-deps`는 시스템의 동명 패키지를 재사용하지 않고 새 가상환경 안에 설치하면서 일반 의존성 설치를 다음 단계로 미룬다.
5. 일반 PyPI에서 나머지 고정 패키지와 필요한 전이 의존성을 설치한다. 명세 전체를 `--constraint`로 적용해 PyTorch·Torchvision 버전도 제한한다. 이미 설치된 해당 버전은 요구 조건을 만족하며, 업그레이드나 강제 재설치 옵션을 사용하지 않는다. 조건이 충돌하면 실패하도록 한다.
6. `pip check`와 주요 패키지 메타데이터 버전 비교를 수행한다. 이 단계는 실제 GPU 연산 검증을 대신하지 않는다.

설치 위치와 추가 인덱스에 영향을 줄 수 있는 사용자 pip 설정은 스크립트에서 배제한다. pip 캐시, `TMPDIR`, `XDG_CACHE_HOME`, virtualenv 데이터는 프로젝트 내부를 사용한다. 모델 다운로드는 스크립트에 포함하지 않는다.

## CUDA 및 의존성 검증

사용자가 일반 SSH 터미널에서 확인한 결과다. 당시 전체 명령, 실행 시각 및 원본 로그는 제공되지 않았다. 현재 가상환경의 패키지 메타데이터와 `pip check` 결과, 로컬 모델 파일의 존재를 대조했다.

| 검증 항목 | 확인된 결과 |
| --- | --- |
| PyTorch Import | PASS (2.8.0) |
| CUDA Availability | PASS (`True`, PyTorch CUDA 12.6) |
| GPU Device Recognition | Orin |
| NumPy → PyTorch Tensor 변환 | PASS |
| CUDA 행렬 곱셈 | PASS |
| 결과를 NumPy로 반환하고 검증 | PASS |
| Python 의존성 검사 | PASS (`No broken requirements found.`) |
| YOLO26n pretrained weights 다운로드 | PASS (`models/yolo26n.pt`) |

## 트러블슈팅

### venv 생성과 시스템 의존성

표준 `python3.10 -m venv`로 pip를 포함한 환경을 만드는 단계에서 `ensurepip`를 사용할 수 없는 문제가 있었다. Ubuntu에서 Python 3.10용 `venv` 구성 요소가 빠졌을 때 나타나는 유형이다. 원래 오류 전문은 남아 있지 않으며, 재현 시에는 `venv` 생성 로그에서 실패 지점이 `ensurepip`인지 확인한다. 시스템 패키지 변경을 피하기 위해 프로젝트 내부에 `virtualenv.pyz`를 두고 pip가 포함된 `.venv`를 구성했다. 현재 `.venv/pyvenv.cfg`와 패키지 검사에서 이 환경을 확인했다. 새 호스트에서는 Python 3.10 지원 여부와 `--system-site-packages`로 유입되는 패키지 버전을 함께 점검한다.

### ARM64 휠과 CUDA 호환성

다른 환경용 빌드를 설치하면 플랫폼 태그에서 설치가 거절되거나, import가 되더라도 해당 Jetson에서 CUDA를 사용할 수 없을 수 있다. CPU 아키텍처와 JetPack의 CUDA 라이브러리 양쪽에 호환되어야 하기 때문이다. `uname -m`, 설치 출처, `torch.version.cuda`, `torch.cuda.is_available()`로 확인하고 JP6/CUDA 12.6 인덱스에서 PyTorch 2.8.0과 Torchvision 0.23.0을 함께 고정했다. 일반 SSH에서 Orin 장치 조회 및 CUDA 행렬 곱셈을 확인했다. 다른 JetPack에서는 동일한 버전 번호만으로 휠 호환성을 판단할 수 없다.

### NumPy 2.x ABI 문제

NumPy 2.x를 사용할 때 PyTorch의 NumPy 연동이 실패했다. ABI(Application Binary Interface)는 컴파일된 모듈이 런타임에서 다른 라이브러리의 데이터와 함수를 해석하는 규약이다. NumPy 1.x의 C API/ABI를 사용해 빌드된 확장 모듈은 NumPy 2.x에서 import나 배열 변환에 실패할 수 있다. 설치 메타데이터가 허용하는 버전 범위와 바이너리가 실제로 호환되는 범위는 서로 다를 수 있다. [NumPy ABI 오류 안내](https://numpy.org/doc/2.2/user/troubleshooting-importerror.html)

진단할 때는 NumPy와 PyTorch 버전을 확인하고, import와 `torch.from_numpy()` 및 `Tensor.numpy()` 호출을 차례로 시험한다. 이 실험에서는 기존 Jetson 빌드를 유지하면서 NumPy를 1.26.4로 고정했다. 최종 환경에서 NumPy → PyTorch → CUDA 행렬 곱셈 → NumPy 왕복 검증을 통과했다. 처음 실패한 정확한 NumPy 버전과 오류 전문은 확보하지 못했다. 다른 환경에서 NumPy 2.x가 필요하면 해당 ABI를 지원하는 빌드로 바꾼 뒤 배열 변환까지 별도로 검증한다.

### OpenCV 의존성과 NumPy 고정

OpenCV를 조정하는 과정에서는 패키지의 NumPy 요구 범위를 함께 고려해야 했다. 다른 OpenCV 배포판이나 최신 버전을 함께 설치하면 `cv2` 이름이 충돌하거나 pip가 NumPy 2.x를 요구할 수 있다. 현재 OpenCV 메타데이터의 Python 3.10 요구 조건 `numpy>=1.21.2`를 확인하고, `opencv-python-headless==4.11.0.86`과 `numpy==1.26.4`를 함께 고정했다. 최종 `pip check`와 OpenCV를 사용하는 [YOLO26n 추론](yolo_inference.md)이 통과했다. 이전에 충돌한 OpenCV 버전과 설치 순서는 확인되지 않았다. 새 Python 버전에서는 패키지의 버전별 의존성 조건을 다시 확인한다.

### CFFI와 pycparser

CFFI는 Python에서 C 인터페이스를 호출하는 데 쓰인다. 이 환경에서 누락된 CFFI 관련 의존성을 정리하면서 CPython의 `cffi` 메타데이터가 `pycparser`도 요구함을 확인했다. `cffi==2.1.1`, `pycparser==3.11`을 명세에 추가해 최종 `pip check`를 통과했다. 처음 누락이 발생한 설치 경로와 예외 로그는 확인되지 않았다. 재현할 때는 실행에 사용하는 가상환경의 메타데이터를 읽어 누락 패키지와 요구 조건을 확인한다.

### Codex 샌드박스와 일반 SSH 터미널

기존 [네이티브 CUDA 기록](cuda_basics.md)에서는 샌드박스에 `/dev/nvmap`이 보이지 않았고 GPU 초기화가 오류 999로 실패했다. 일반 SSH 터미널에서는 GPU 장치와 실제 CUDA 연산이 확인되었다. 샌드박스의 장치 접근 제한으로 인한 실패를 패키지 자체의 실패로 판단하거나 정상 환경을 재설치하지 않는다. 구체적인 제한 정책은 확인하지 않았으며, PyTorch GPU 성공 기록은 사용자의 일반 SSH 터미널 결과다.

## 한계 및 다음 검증

- 시스템 패키지를 함께 참조하므로 호스트 환경 변화가 영향을 준다.
- 전이 의존성과 virtualenv.pyz의 버전·해시가 고정되지 않았으며 인덱스 제공 파일도 바뀔 수 있다. 같은 버전 번호만으로 동일 바이너리 재현을 보장하지 않는다.
- 새 설치 스크립트의 실제 다운로드·설치와 새 환경의 GPU 동작은 미검증이다. 현재 정상 환경을 이용해 설치를 시험하지 않았다.
- `pip check`는 선언된 의존성 관계 검사이며 바이너리 ABI나 GPU 접근을 보장하지 않는다.
- 후속 [Lab 04-B](yolo_inference.md)와 [Lab 04-C](yolo_benchmark.md)에서 이 환경으로 추론과 성능 측정·커널 추적을 완료했다. [Lab 04-D](yolo_precision_evaluation.md)에서는 COCO 500장으로 정확도를 평가했다.

## 재현 방법

### 환경 구성 및 의존성 확인

현재 정상 환경에서는 실행할 필요가 없다. 다음 명령은 향후 별도로 다운로드 승인을 받은 새 Jetson 환경의 프로젝트 루트에서 사용자가 실행할 재현 명령이다. 이번 작업에서는 실행하지 않았다.

```bash
./scripts/setup_yolo_env.sh
```

중간 실패 시 부분적으로 생성된 `.venv`는 남으며 재실행도 중단된다. 기존 환경과 실패한 새 환경의 구분 및 정리 여부는 사용자가 판단해야 한다. 스크립트는 자동 삭제하지 않는다.

기존 환경의 버전과 의존성만 확인하려면 프로젝트 루트에서 다음 명령을 사용할 수 있다. 패키지를 import하지 않으므로 GPU 초기화나 YOLO 설정 파일 생성을 유발하지 않는다.

```bash
PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 .venv/bin/python -B -m pip check
.venv/bin/python -B - <<'PY'
from importlib import metadata
from pathlib import Path

for line in Path("requirements/yolo-jetson.txt").read_text().splitlines():
    if not line or line.startswith("#"):
        continue
    name, expected = line.split("==")
    actual = metadata.version(name)
    print(f"{name}: 기대={expected}, 실제={actual}")
    assert actual == expected, name
PY
```

### 모델 다운로드 방법

사용자는 YOLO26n 모델 다운로드 성공을 확인했다. 이번 작업에서도 `models/yolo26n.pt` 파일의 존재를 확인했으며 다시 다운로드하거나 로드하지 않았다.

아래 명령은 모델이 없는 환경에서 별도 다운로드 승인을 받은 후 사용할 예시다. 기존 모델이 있으면 다운로드하지 않는다. 체크섬 기준값은 제공되지 않았으므로 무결성을 검증했다고 기록하지 않는다.

```bash
mkdir -p models
if [ -e models/yolo26n.pt ] || [ -L models/yolo26n.pt ]; then
  echo '기존 모델을 유지합니다.'
else
  curl --fail --location \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt \
    --output models/yolo26n.pt.part && \
    mv models/yolo26n.pt.part models/yolo26n.pt
fi
```

### CUDA 및 의존성 검증

일반 SSH 터미널에서 아래 Smoke Test로 같은 검증 흐름을 재현할 수 있다. 장치 이름과 결과 Tensor 장치를 확인하고, 작은 행렬 곱셈 결과를 NumPy의 CPU 기준값과 대조한다.

```bash
CUDA_CACHE_DISABLE=1 .venv/bin/python -B - <<'PYTEST'
import numpy as np
import torch

data = np.array([[1, 2], [3, 4]], dtype=np.float32)
host_tensor = torch.from_numpy(data)
assert torch.cuda.is_available()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
gpu_tensor = host_tensor.to("cuda:0")
gpu_result = gpu_tensor @ gpu_tensor
assert gpu_result.device.type == "cuda"
np.testing.assert_allclose(gpu_result.cpu().numpy(), data @ data)
print("PASS: NumPy → PyTorch → CUDA → NumPy")
PYTEST
```

스크립트 문법 검사와 주요 의존성 확인에는 `bash -n scripts/setup_yolo_env.sh`, `pip check`를 사용한다. `git check-ignore -v .venv/bin/python .cache/pip/test-cache models/yolo26n.pt`로 Git 제외 규칙을 확인할 수 있다.

## 참고 자료

- 설치 출처: [Jetson PyTorch 인덱스](https://pypi.jetson-ai-lab.io/jp6/cu126), [virtualenv.pyz](https://bootstrap.pypa.io/virtualenv/3.10/virtualenv.pyz)
- 모델 출처: [YOLO26n 모델 파일](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)
- 기존 실험: [네이티브 CUDA](cuda_basics.md), [Docker CUDA 연동](docker_basics.md)
