# Lab 02. Native CUDA Programming

**상태 · Completed**

## 실험 목적과 연산 구조

Jetson에서 CUDA C++ 프로그램을 직접 컴파일하고 실제 GPU Kernel 실행을 검증한다. Host(CPU)는 입력 준비, 메모리 관리, Kernel 실행 요청과 결과 검증을 담당한다. Device(GPU)는 각 원소에 독립적인 덧셈을 병렬로 처리한다. 같은 식을 CPU에서는 반복문, GPU에서는 스레드 인덱스로 구현해 결과를 대조한다.

실행 환경은 Jetson Orin Nano Super, ARM64, CUDA Toolkit 12.6.68이다. OS·JetPack 구성은 [Lab 01](labs/lab-01-jetson-environment.md)에 정리했다.

## 구현 방법

[Vector Addition 소스](../src/cuda/vector_add.cu)는 `nvcc`와 CUDA Runtime으로 Jetson GPU에서 정수 벡터 두 개를 더한다.

1. CPU에서 CUDA 런타임 버전, 현재 GPU 이름, 컴퓨트 기능(Compute Capability)을 조회한다. `sm_87`은 컴퓨트 기능 8.7을 대상으로 컴파일하는 옵션이다.
2. CPU에서 입력을 준비하고 `cudaMalloc`으로 GPU용 버퍼 하나를 할당해 두 입력 구간과 결과 구간으로 나눈다. `cudaMemcpy`로 두 입력을 호스트에서 디바이스로 복사한다.
3. CUDA 커널을 5개 블록으로 실행한다. 블록당 스레드는 256개이며, 각 스레드는 벡터 원소 하나를 처리한다. 인덱스가 1,025 이상인 스레드는 건너뛴다.
4. `cudaGetLastError`로 커널 실행 요청 오류를 확인하고, `cudaDeviceSynchronize`로 커널이 끝날 때까지 기다리며 실행 오류를 확인한다.
5. `cudaMemcpy`로 결과를 CPU에 복사한 뒤, 1,025개 원소를 CPU가 계산한 값과 비교한다. 마지막으로 `cudaFree`로 버퍼를 해제한다.

## 실제 실행 결과

### 기존 Codex 샌드박스 실행 실패 기록

- ARM64 환경에서 `nvcc` 12.6.68로 컴파일했다. `cuobjdump`에서 `sm_87` 바이너리를 확인했다.
- 현재 샌드박스에서 실행한 결과 종료 코드는 `1`이었다. 출력에서 핵심 줄은 다음과 같다.

  ```text
  CUDA runtime version: 12.6 (12060)
  NvRmMemInitNvmap failed with No such file or directory
  356: Memory Manager Not supported
  ****NvRmMemMgrInit failed**** error type: 196626
  cudaGetDevice failed: unknown error (999)
  ```

- 이 세션에서는 `/dev/nvmap`이 보이지 않았다. 디바이스 초기화 중 종료되어 GPU 이름, 컴퓨트 기능, 커널 실행 및 CPU 결과와의 일치 여부는 확인하지 못했다. 정상 환경에서 모든 원소가 일치하면 `PASS: all 1025 GPU results match the CPU calculation.`이 출력되고, 메모리 해제까지 성공하면 종료 코드는 `0`이다.

### VSCode 일반 SSH 터미널 실행 성공 기록

사용자가 VSCode 일반 SSH 터미널에서 CUDA 프로그램을 직접 실행하여 다음 출력을 확인했다. 이번 문서 수정 중에 프로그램을 재실행한 결과는 아니다.

```text
CUDA runtime version: 12.6 (12060)
CUDA device 0: Orin
Compute capability: 8.7
PASS: all 1025 GPU results match the CPU calculation.
```

사용자는 같은 일반 SSH 터미널에서 `/dev/nvmap` 및 `/dev/nvhost` 관련 장치 파일도 정상적으로 확인했다. 위 출력은 Orin GPU에서 CUDA 커널을 실행하고, GPU 계산 결과 1,025개가 CPU 계산과 모두 일치했음을 보여 준다. 일반 SSH 실행의 정확한 명령, 실행 시각 및 종료 코드는 별도로 제공되지 않았다.

### 실행 환경 비교 및 원인 판단

| 확인 항목 | 기존 Codex 샌드박스 | VSCode 일반 SSH 터미널 |
| --- | --- | --- |
| CUDA 런타임 | 12.6 (12060) | 12.6 (12060) |
| GPU 관련 장치 파일 | `/dev/nvmap`이 보이지 않음 | `/dev/nvmap` 및 `/dev/nvhost` 관련 장치 파일 정상 확인 |
| GPU 초기화 | `cudaGetDevice`에서 오류 999로 실패 | Orin, 컴퓨트 기능 8.7 확인 |
| 실제 GPU 계산 검증 | 초기화 실패로 확인 불가 | 1,025개 결과 모두 CPU 계산과 일치 |

일반 SSH 터미널에서는 실제 GPU 연산이 성공했고, 기존 샌드박스에서는 `/dev/nvmap`이 보이지 않으며 장치 초기화에 실패했다. 이 차이를 근거로 기존 오류의 원인은 Codex 샌드박스의 GPU 장치 접근 제한으로 판단한다. 구체적인 제한 정책이나 설정은 확인하지 않았으며, 이번 작업에서는 패키지 설치나 시스템 설정 변경 없이 실행 기록만 비교했다.

## 검증 범위와 다음 Lab

1,025개 원소의 정수 계산 결과로 GPU Kernel과 결과 복사를 검증했다. CUDA API의 실행 경로를 확인하는 작은 예제이며 처리량과 CPU/GPU 속도 차이는 측정하지 않았다. [Lab 03](docker_basics.md)에서는 같은 바이너리를 Docker 컨테이너에서도 검증한다.

## 재현 명령

프로젝트 루트에서 실행한다. 컴파일 임시 파일과 실행 파일은 `build/`에 두고, 실행 시 CUDA 디스크 캐시를 비활성화한다.

```bash
mkdir -p build
TMPDIR="$PWD/build" /usr/local/cuda/bin/nvcc -arch=sm_87 src/cuda/vector_add.cu -o build/vector_add
/usr/local/cuda/bin/cuobjdump --list-elf build/vector_add
CUDA_CACHE_DISABLE=1 ./build/vector_add
```
