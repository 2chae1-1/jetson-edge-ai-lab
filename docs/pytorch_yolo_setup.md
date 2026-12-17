# Lab 04-A: PyTorch 및 YOLO26n GPU 추론 환경 구성

## 실험 목적

Jetson에서 CUDA를 사용하는 PyTorch 환경을 구성하고 YOLO26n 실험에 필요한 패키지와 모델을 준비한다. 환경 구성과 NumPy·PyTorch·CUDA 간 데이터 변환 검증을 다룬다. YOLO 추론 코드와 CPU/GPU 성능 측정은 다음 실험 범위다.

현재 환경은 사용자가 일반 SSH 터미널에서 검증했다. 이번 작업에서는 기존 `.venv`의 패키지 메타데이터와 의존성만 읽기 전용으로 확인했으며 설치 스크립트, GPU 연산, YOLO 추론을 실행하지 않았다.

## 하드웨어 및 소프트웨어 환경

아래 환경은 사용자가 제공한 실험 조건이다. Python 및 주요 패키지 버전은 이번 작업에서도 메타데이터로 대조했다.

| 항목 | 환경 |
| --- | --- |
| 하드웨어 | NVIDIA Jetson Orin Nano Super 8GB |
| OS / 아키텍처 | Ubuntu 22.04.5 LTS / aarch64 |
| JetPack 기반 버전 | 6.2.1 |
| L4T | 36.4.4 |
| CUDA 툴킷 | 12.6.68 |
| TensorRT | 10.3.0 |
| Python | 3.10.12 |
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

## 구현 및 환경 재현 방법

관련 파일은 [설치 스크립트](../scripts/setup_yolo_env.sh)와 [의존성 명세](../requirements/yolo-jetson.txt)다. 명세는 검증된 주요 패키지 7개의 버전 고정 목록이며, 모든 전이 의존성·휠 해시·빌드 출처까지 고정한 Lockfile은 아니다.

스크립트의 순서는 다음과 같다.

1. 실행 위치와 관계없이 프로젝트 루트를 찾는다. 기존 `.venv`가 있으면 다운로드나 설치 전에 중단한다. 삭제·덮어쓰기·자동 복구를 하지 않는다.
2. Python 3.10과 aarch64 여부를 확인하고, `.cache/` 아래에 임시 파일·pip 캐시·virtualenv 데이터를 보관한다.
3. `.cache/virtualenv.pyz`가 없을 때만 지정 URL에서 받는다. `--system-site-packages --no-download --no-periodic-update`로 새 `.venv`를 만든다.
4. `torch==2.8.0`, `torchvision==0.23.0`을 Jetson 전용 인덱스에서 먼저 설치한다. 이 단계의 `--ignore-installed --no-deps`는 시스템의 동명 패키지를 재사용하지 않고 새 가상환경 안에 설치하면서 일반 의존성 설치를 다음 단계로 미룬다.
5. 일반 PyPI에서 나머지 고정 패키지와 필요한 전이 의존성을 설치한다. 명세 전체를 `--constraint`로 적용해 PyTorch·Torchvision 버전도 제한한다. 이미 설치된 해당 버전은 요구 조건을 만족하며, 업그레이드나 강제 재설치 옵션을 사용하지 않는다. 조건이 충돌하면 실패하도록 한다.
6. `pip check`와 주요 패키지 메타데이터 버전 비교를 수행한다. 이 단계는 실제 GPU 연산 검증을 대신하지 않는다.

설치 위치와 추가 인덱스에 영향을 줄 수 있는 사용자 pip 설정은 스크립트에서 배제한다. pip 캐시, `TMPDIR`, `XDG_CACHE_HOME`, virtualenv 데이터는 프로젝트 내부를 사용한다. 모델 다운로드는 스크립트에 포함하지 않는다.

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

## 모델 다운로드 방법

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

## 실제 결과

사용자가 일반 SSH 터미널에서 확인한 결과다. 당시의 전체 명령, 실행 시각 및 원본 로그는 제공되지 않았다.

| 검증 항목 | 확인된 결과 |
| --- | --- |
| PyTorch / Torchvision | 2.8.0 / 0.23.0 |
| CUDA | 12.6 |
| CUDA Available | True |
| GPU | Orin |
| NumPy → PyTorch → CUDA 행렬 곱셈 → NumPy 변환 | PASS |
| pip check | `No broken requirements found.` |
| YOLO26n 모델 다운로드 | 성공 |
| YOLO26n 추론 성공 여부 | 미검증 |
| CPU/GPU 지연 시간·처리량·자원 사용량 비교 | 미검증 |

이번 작업의 읽기 전용 검사에서도 주요 패키지 7개의 설치 메타데이터가 명세와 일치했고 `pip check`가 통과했다. GPU 연산은 재실행하지 않았다.

작성한 스크립트의 문법과 Git 제외 규칙은 다음 명령으로 확인했다. 모두 통과했으며 `.venv`, `.cache`, `models` 내부의 Git 추적 파일도 없었다. `.gitignore`는 기존 규칙으로 충분하여 변경하지 않았다.

```bash
bash -n scripts/setup_yolo_env.sh
git diff --check
git check-ignore -v .venv/bin/python .cache/pip/test-cache models/yolo26n.pt
git ls-files .venv .cache models
```

## 결과 분석

사용자가 확인한 CUDA 행렬 곱셈과 NumPy 변환 성공은 PyTorch가 Orin GPU에서 연산하고 결과를 CPU의 NumPy로 반환할 수 있음을 보여 준다. 모델 파일 다운로드 성공과 패키지 의존성 검사는 YOLO 추론 성공을 입증하지 않는다. 정확도와 CPU/GPU 성능 차이도 아직 판단할 수 없다.

## 트러블슈팅

### NumPy ABI와 OpenCV 버전

NumPy 1.x의 C API/ABI를 기준으로 빌드된 확장 모듈은 NumPy 2.x에서 로드나 데이터 변환에 실패할 수 있다. NumPy의 [ABI 오류 안내](https://numpy.org/doc/stable/user/troubleshooting-importerror.html)는 호환되는 NumPy 버전 사용 또는 확장 모듈 재빌드를 설명한다.

이 실험의 재발 방지 구성은 `numpy==1.26.4`와 `opencv-python-headless==4.11.0.86`의 동시 고정이다. OpenCV만 최신 버전으로 올리면서 NumPy 요구 조건이 바뀌는 것을 피한다. 현재 OpenCV 메타데이터의 Python 3.10 요구 조건 `numpy>=1.21.2`는 이 고정 버전과 양립한다. 최종 구성에서 NumPy·PyTorch·CUDA 왕복 변환 PASS가 확인되었다. 이전 충돌 당시의 정확한 예외 메시지, 패키지 조합, 수정 명령 순서는 제공되지 않아 재구성하지 않는다.

### cffi와 pycparser 의존성

현재 메타데이터에서 CPython의 `cffi`는 `pycparser`를 요구한다. 검증된 해결 구성인 `cffi==2.1.1`, `pycparser==3.11`을 모두 명시하여 누락을 방지한다. 최종 `pip check`는 통과했다. 어떤 패키지 설치 경로에서 cffi 문제가 시작되었는지와 당시 오류 로그는 제공되지 않았으므로 원인을 특정 패키지로 단정하지 않는다.

### Codex 샌드박스와 일반 SSH 터미널

기존 [네이티브 CUDA 기록](cuda_basics.md)에서는 샌드박스에 `/dev/nvmap`이 보이지 않았고 GPU 초기화가 오류 999로 실패했다. 일반 SSH 터미널에서는 GPU 장치와 실제 CUDA 연산이 확인되었다. 샌드박스의 장치 접근 제한으로 인한 실패를 패키지 자체의 실패로 판단하거나 정상 환경을 재설치하지 않는다. 구체적인 제한 정책은 확인하지 않았으며, 이번 PyTorch GPU 성공 기록은 사용자의 일반 SSH 터미널 결과다.

## 한계 및 다음 검증

- 시스템 패키지를 함께 참조하므로 호스트 환경 변화가 영향을 준다.
- 전이 의존성과 virtualenv.pyz의 버전·해시가 고정되지 않았으며 인덱스 제공 파일도 바뀔 수 있다. 같은 버전 번호만으로 동일 바이너리 재현을 보장하지 않는다.
- 새 설치 스크립트의 실제 다운로드·설치와 새 환경의 GPU 동작은 미검증이다. 현재 정상 환경을 이용해 설치를 시험하지 않았다.
- `pip check`는 선언된 의존성 관계 검사이며 바이너리 ABI나 GPU 접근을 보장하지 않는다.
- YOLO26n 추론 코드, 추론 성공 여부 및 CPU/GPU 성능 측정은 후속 실험에서 확인한다.

## 참고 자료

- 설치 출처: [Jetson PyTorch 인덱스](https://pypi.jetson-ai-lab.io/jp6/cu126), [virtualenv.pyz](https://bootstrap.pypa.io/virtualenv/3.10/virtualenv.pyz)
- 모델 출처: [YOLO26n 모델 파일](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)
- 기존 실험: [네이티브 CUDA](cuda_basics.md), [Docker CUDA 연동](docker_basics.md)
