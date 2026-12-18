# Lab 03. Docker GPU Integration

**상태 · Completed**

## 실험 목적

Jetson에서 NVIDIA Container Runtime으로 GPU 접근을 구성하고, [Lab 02](cuda_basics.md)에서 검증한 바이너리를 컨테이너 안에서 실행해 결과를 대조한다. 사용자가 일반 SSH 터미널에서 실제 GPU 연산을 검증한 기록에 근거한다.

## Docker를 사용하는 이유

Docker는 실행에 필요한 사용자 공간 라이브러리와 도구를 이미지로 묶어 실행 환경을 재현하기 쉽게 한다. 이번 실습에서는 호스트에서 빌드한 `build/vector_add`를 CUDA 런타임 이미지 안에서 실행하여 컨테이너에서도 Jetson GPU를 사용할 수 있는지 확인한다. 호스트의 커널과 GPU 드라이버도 필요하므로 이미지 하나만으로 모든 하드웨어 환경이 독립되는 것은 아니다.

## Image와 Container

이미지(Image)는 파일 시스템과 실행 설정을 담은 실행 환경의 원본이다. 컨테이너(Container)는 이미지를 바탕으로 생성한 실행 인스턴스다. 같은 이미지에서 여러 컨테이너를 만들 수 있으며 컨테이너는 종료 후에도 남을 수 있다. 이 실습의 `--rm` 옵션은 실행 종료 후 컨테이너를 자동 삭제한다. 이미지는 그대로 남는다.

## Docker와 Python venv

| 항목 | Python venv | Docker |
| --- | --- | --- |
| 주요 격리 대상 | Python 패키지와 실행 환경 | 사용자 공간 파일 시스템, 라이브러리, 프로세스 등의 실행 환경 |
| 시스템 라이브러리 | 호스트 환경에 의존 | 이미지에 포함 가능 |
| 커널 | 호스트 커널 사용 | 호스트 커널 공유 |
| CUDA GPU 사용 | 호스트의 CUDA·드라이버 환경에 의존 | 이미지의 CUDA 런타임과 호스트 드라이버를 NVIDIA Container Runtime으로 연결 |

이번 예제는 C++ CUDA 프로그램이므로 Python venv를 사용하지 않는다.

## NVIDIA Container Runtime의 역할

NVIDIA Container Runtime은 컨테이너가 GPU 장치와 필요한 호스트 드라이버 라이브러리에 접근하도록 연결한다. GPU를 에뮬레이션하거나 드라이버를 대체하지 않는다. 이번 환경에서는 런타임 등록을 확인했으며 `--runtime=nvidia`로 명시적으로 선택한다. 이미지와 호스트 JetPack·드라이버의 호환성도 필요하다.

## Bind Mount

Bind Mount는 호스트의 디렉터리를 컨테이너 경로에 연결한다. 스크립트는 프로젝트 루트를 `/workspace`에 읽기 전용으로 연결하고 기존 `/workspace/build/vector_add`를 실행한다. 소스나 실행 파일을 이미지에 복사할 필요가 없으며, 컨테이너는 이 마운트를 통해 프로젝트 파일을 수정할 수 없다.

`--network=none`은 컨테이너의 외부 네트워크 연결을 차단한다. `CUDA_CACHE_DISABLE=1`은 CUDA 디스크 캐시 생성을 비활성화한다.

## 실제 검증 결과 및 Native CUDA와의 비교

사용자가 제공한 컨테이너 실행 결과는 다음과 같다.

- Docker 버전: `28.2.2`
- NVIDIA Container Runtime 등록 확인
- 이미지: `nvcr.io/nvidia/l4t-cuda:12.6.11-runtime`
- 이미지 크기: `2.09GB`
- 실행 후 `docker ps -a` 확인 결과: 남은 컨테이너 없음

| 확인 항목 | 네이티브 CUDA (Lab 02) | Docker CUDA (Lab 03) |
| --- | --- | --- |
| 실행 환경 | VSCode 일반 SSH 터미널의 호스트 | 일반 SSH 터미널에서 실행한 컨테이너 |
| CUDA 런타임 | 12.6 (12060) | 12.6 (12060) |
| GPU | Orin | Orin |
| 컴퓨트 기능 | 8.7 | 8.7 |
| GPU 연산 검증 | 1,025개 모두 CPU 계산과 일치 | 1,025개 모두 CPU 계산과 일치 |

기존 프로그램에서 위 성공 결과에 해당하는 출력은 다음과 같다.

```text
CUDA runtime version: 12.6 (12060)
CUDA device 0: Orin
Compute capability: 8.7
PASS: all 1025 GPU results match the CPU calculation.
```

두 환경 모두 실제 GPU 커널 연산 결과가 CPU 계산과 일치했다. 실행 시간이나 처리량은 측정하지 않았으므로 성능 차이는 판단하지 않는다. 기존 샌드박스의 GPU 접근 실패와 네이티브 성공 기록은 [CUDA 실행 기록](cuda_basics.md)에 정리되어 있다. 새 스크립트 자체의 실제 GPU 실행은 사용자가 일반 SSH 터미널에서 추가 확인해야 한다.

## Docker 소켓 권한 오류

Docker CLI는 일반적으로 Unix 소켓을 통해 Docker 데몬에 요청한다. 현재 사용자가 소켓에 접근할 권한이 없으면 `permission denied`가 발생할 수 있다. Docker 그룹 변경 뒤 기존 로그인 세션에 권한이 반영되지 않은 경우도 있다. 데몬 미실행이나 다른 Docker 컨텍스트 사용으로 인한 연결 오류와 구분해야 한다.

일반 SSH 터미널에서 다음 읽기 전용 명령으로 확인할 수 있다.

```bash
id
ls -l /var/run/docker.sock
docker context show
docker info
```

이번 환경에서는 `linux` 사용자가 `docker` 그룹에 속하지 않아 일반 SSH 터미널에서 Docker 소켓 접근 권한 오류가 발생했다. 사용자는 `sudo docker run`을 이용한 수동 GPU 실행이 이미 성공했음을 확인했다. 변경된 스크립트의 실행 결과는 아직 확인하지 않았다.

스크립트의 기본값은 일반 사용자 권한의 `docker`다. 접근 오류 시 자동으로 권한을 높이지 않고 `--sudo` 옵션을 안내한 뒤 종료한다. 사용자가 명시적으로 `--sudo`를 전달하면 Docker 명령(`info`, `image inspect`, `run`)만 `sudo docker`로 실행한다. 스크립트 전체를 관리자 권한으로 실행할 필요가 없으며, 나머지 경로 확인과 실행 파일 검사는 일반 사용자 권한으로 수행한다. sudo 정책에 따라 비밀번호 입력이나 실행 승인이 필요할 수 있다.

소켓 권한·그룹·서비스 설정은 변경하지 않는다. Docker 소켓 접근 권한은 호스트에 강력한 제어 권한을 부여하므로 변경이 필요하면 별도 승인을 받아야 한다.

## 프로젝트 외부 저장 예외

Docker 이미지는 프로젝트의 `docker/` 폴더나 Bind Mount 경로가 아니라 Docker 데몬이 관리하는 저장소에 저장된다. 일반적인 기본 경로는 `/var/lib/docker`이며 실제 경로는 아래 명령으로 확인한다. 이번 작업에서는 해당 경로를 조회하거나 변경하지 않았다.

```bash
docker info --format '{{.DockerRootDir}}'
```

이번 실습에서 이미 사용한 2.09GB 이미지는 프로젝트 외부 저장 예외에 해당한다. 기존 이미지의 검증 결과만 기록하며 새 다운로드나 저장소 이전은 수행하지 않는다. 향후 이미지 다운로드나 프로젝트 외부 저장이 필요하면 AGENTS.md에 따라 먼저 명시적 승인을 받아야 한다. `--rm`은 컨테이너만 삭제하므로 이미지와 Docker 관리 데이터의 저장 공간은 남는다.

## 실행 명령

아래는 기존 검증 결과를 재현하기 위한 명령이다. 완료 당시의 정확한 전체 명령과 실행 시각은 제공되지 않았다. 일반 SSH 터미널에서 사용자가 실행한다.

프로젝트 루트에서 실행 환경과 기존 이미지를 확인한다. 이미지가 없으면 스크립트는 자동 다운로드하지 않고 종료한다. `--pull=never`도 적용하여 실행 시 다운로드를 차단한다.

```bash
docker --version
docker info --format '{{json .Runtimes}}'
docker image inspect nvcr.io/nvidia/l4t-cuda:12.6.11-runtime
```

`build/vector_add`가 없으면 프로젝트 루트에서 기존 소스를 빌드한다. 스크립트는 자동 빌드하지 않는다.

```bash
mkdir -p build
TMPDIR="$PWD/build" /usr/local/cuda/bin/nvcc -arch=sm_87 src/cuda/vector_add.cu -o build/vector_add
```

네이티브 실행과 Docker 실행을 비교한다. 스크립트는 자신의 위치에서 프로젝트 루트를 찾으므로 다른 작업 디렉터리에서도 절대 경로로 실행할 수 있다.

```bash
CUDA_CACHE_DISABLE=1 ./build/vector_add
./scripts/run_cuda_docker.sh
docker ps -a
```

소켓 권한 오류가 발생하고 사용자가 sudo 사용을 승인하는 경우에만 다음 명령을 직접 실행한다. `sudo ./scripts/run_cuda_docker.sh`로 스크립트 전체를 실행하지 않는다.

```bash
./scripts/run_cuda_docker.sh --sudo
sudo docker ps -a
```

위의 환경·이미지 확인 명령도 권한 오류가 발생하면 사용자의 명시적 승인 아래 `sudo docker`로 실행한다. `--sudo`를 사용해도 이미지 자동 다운로드 방지, 읽기 전용 Bind Mount, 외부 네트워크 차단과 컨테이너 자동 삭제 조건은 동일하다.

기본 모드에서 스크립트가 수행하는 실제 컨테이너 실행 명령은 다음과 같다. `--sudo` 모드에서는 첫 명령만 `sudo docker run`으로 바뀐다. 프로젝트 루트에서 직접 실행할 때도 같은 설정을 사용한다.

```bash
docker run --rm --pull=never \
  --runtime=nvidia \
  --network=none \
  --mount "type=bind,source=$PWD,target=/workspace,readonly" \
  --workdir /workspace \
  --env CUDA_CACHE_DISABLE=1 \
  --entrypoint /workspace/build/vector_add \
  nvcr.io/nvidia/l4t-cuda:12.6.11-runtime
```

## 다음 Lab

[Lab 04](labs/lab-04-yolo26n/README.md)에서는 Jetson의 프로젝트 가상환경에 PyTorch를 구성하고 CUDA 추론을 검증한다.
