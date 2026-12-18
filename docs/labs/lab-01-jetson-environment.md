# Lab 01. Jetson Environment Analysis

**상태 · Completed**

## 실험 목적

NVIDIA Jetson Orin Nano Super의 하드웨어, Linux, CUDA 실행 환경을 파악한다. 이후 CUDA 프로그램, 컨테이너, AI Framework에서 문제가 발생하면 호스트 장치 접근과 사용자 공간 라이브러리의 호환성을 각각 확인할 수 있도록 기준 정보를 기록한다.

## SoC와 소프트웨어 구성

Jetson의 CPU는 운영체제와 애플리케이션을 실행하고 GPU에 연산을 요청한다. GPU는 CUDA Kernel의 병렬 연산을 담당한다. Jetson의 CPU와 통합 GPU는 물리 DRAM을 공유하므로, CPU 프로세스와 GPU 모델이 사용하는 메모리를 함께 고려해야 한다. CUDA의 Host/Device 메모리 할당과 복사 API는 [Lab 02](../cuda_basics.md)에서 확인한다.

JetPack은 NVIDIA의 Jetson SDK 구성이고, L4T(Jetson Linux)는 커널과 보드 지원 소프트웨어 등 플랫폼 기반을 제공한다. CUDA Toolkit은 GPU 프로그램을 빌드하는 도구와 라이브러리를 제공한다. TensorRT는 추론 최적화 및 실행을 위한 라이브러리다. 아래 JetPack 버전은 기존 기준 기록과 L4T·컴퓨팅 스택의 대응 관계에 근거한다. [NVIDIA JetPack 6.2.1](https://developer.nvidia.com/embedded/jetpack-sdk-621)

| 확인 항목 | 결과 및 근거 |
| --- | --- |
| 보드 | NVIDIA Jetson Orin Nano Super 8GB. Device Tree에서 Super 개발 키트 식별 |
| CPU | Cortex-A78AE, 논리 CPU 6개(0–5), 코어당 스레드 1개. `lscpu` |
| GPU | Orin, Compute Capability 8.7. 일반 SSH의 Native CUDA 장치 조회 |
| OS / 아키텍처 | Ubuntu 22.04.5 LTS / `aarch64` |
| Linux 커널 / L4T | `5.15.148-tegra` / 36.4.4 |
| JetPack 기준 | 6.2.1. `nvidia-jetpack` 메타패키지는 현재 패키지 목록에서 확인되지 않음 |
| CUDA | `nvcc` 12.6.68, Native CUDA Runtime 12.6(12060) |
| TensorRT / cuDNN | TensorRT 10.3.0, cuDNN 9.3.0. 설치 패키지 버전 기준 |
| RAM / 저장 공간 | `MemTotal` 7,802,752 kB. 프로젝트 시작 당시 가용 저장 공간 기록은 34 GB |

## 전력 모드와 시스템 자원

`nvpmodel`의 전력 모드는 CPU 코어 활성화와 CPU·GPU 등의 클럭 상한을 바꿀 수 있다. 로컬 설정 파일에서 `15W`, `25W`, `MAXN_SUPER`, `7W` 프로파일과 기본 설정 `ID=1`(`25W`)을 확인했다. 기본 설정과 실제 적용 중인 모드는 별도 정보이며, Lab 04 측정 당시 적용 모드와 클럭은 기록되지 않았다. 일반 SSH의 `nvpmodel -q`로 현재 모드를 조회할 수 있다. [Jetson Orin Nano 개발 키트 가이드](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/howto.html)

`tegrastats`는 RAM, SWAP, CPU·GPU 사용률, 온도와 전력 관련 지표를 확인하는 도구다. 부하 분석에서는 수집 시각과 구간을 기록해야 지연 시간과 자원 상태를 연결할 수 있다. Lab 04의 유휴 상태 관측 및 별도 GPU IEEE FP32 1,000회 부하 자원 측정은 [벤치마크 문서](../yolo_benchmark.md#하드웨어-자원-관측)에 기록했다. [NVIDIA Tegrastats 문서](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)

## 검증 범위와 다음 Lab

보드·OS·CPU·설치 버전은 로컬 조회, GPU 식별과 연산 가능 여부는 기존 일반 SSH 실행 기록에 근거한다. TensorRT 엔진 실행은 미검증이다. Lab 04에서 GPU IEEE FP32 추론 중 시스템 자원을 관측했으며, 과거 통제 벤치마크의 정확한 실행 구간과 전력 모드·클럭은 미확인이다. [Lab 02](../cuda_basics.md)에서는 정수 Vector Addition으로 GPU 장치 초기화부터 결과 검증까지 확인한다.

## 읽기 전용 확인 방법

아래 명령은 보드와 OS, 설치 패키지, 자원 상태를 확인한다. `nvcc --version`은 컴파일러의 버전을 보여 주므로 GPU 연산 여부는 CUDA 프로그램의 실제 실행으로 확인한다.

```bash
tr -d '\0' < /sys/firmware/devicetree/base/model
cat /etc/os-release /etc/nv_tegra_release
uname -m
uname -r
lscpu
/usr/local/cuda/bin/nvcc --version
dpkg-query -W nvidia-l4t-core libnvinfer10 libcudnn9-cuda-12
free -h
df -h .
```
