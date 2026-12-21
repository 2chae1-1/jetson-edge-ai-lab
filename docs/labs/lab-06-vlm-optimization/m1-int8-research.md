# Jetson Orin의 M=1 무패딩 INT8 Linear 조사 및 실험 설계

**상태 · INT8 탐색 완료 (2026-12-20 현지 시간). 최초 조사·실험 설계, 06-H 무패딩 M=1 GPU 실행·정수 정확성·행렬곱 성능 비교·커널 추적 완료**

## 실험 목적 및 배경

[Lab 06-G](README.md#lab-06-g-단일-down_proj-int8-적용-가능성-및-속도-탐색)의 합성 단일 `down_proj` 실험은 완료됐다. 비용 진단의 일반 경로 중앙값은 BF16 0.40684003 ms, INT8 행렬곱 단독 0.21226992 ms, INT8 전체 0.91655017 ms, INT8 버퍼 재사용 전체 0.74717085 ms였다. 버퍼 재사용 후에도 BF16의 약 1.84배 시간이 걸렸다. 독립 진단의 입력 양자화 중앙값은 0.44007032 ms로 여섯 단계 중 가장 컸다. 이 수치는 서로 독립적인 묶음 측정이며 CUDA 커널 자체 시간이나 전체 경로의 가산 가능한 기여율을 의미하지 않는다. [비용 진단 원본](../../../results/vlm/int8_linear_check/run-iczn3m4b/result.json)

최초 조사의 대상은 Decode의 활성값 `x[1, 6144]`, 가중치 `W[2048, 6144]`, 출력 `y[1, 2048]`을 실제 논리 행 수 1로 처리하는 INT8 경로다. W8A8에서 정수 행렬곱 적용 가능성과 동적 양자화·복원을 포함한 지연 시간을 확인하는 실험을 설계했다. INT8 weight-only는 활성값의 동적 양자화가 필요 없는 별도 비교 후보로 다뤘다. 아래 최초 조사 및 설계는 당시 검토한 후보와 실험 계획의 기록이다. 실제 실행한 범위와 최종 판단은 후속 검증 및 Nsight Compute 분석에 정리했다.

## 1. 설치 환경 확인

기존 `.venv-vlm`의 Python으로 PyTorch 라이브러리와 디스패치 테이블을 조회하고 시스템의 CUDA·TensorRT 헤더와 라이브러리를 읽었다. GPU 장치 정보는 06-G에서 실제 GPU 실행한 JSON을 근거로 한다.

| 항목 | 조사 결과 |
| --- | --- |
| GPU | Orin, compute capability 8.7, native BF16 지원 (06-G 원본) |
| PyTorch | 2.8.0, CUDA 12.6 빌드, Git 버전 `3a67bf9c620e8958a1677e68779be08eb34dafa3` |
| CUDA Toolkit | `/usr/local/cuda`, `nvcc` 12.6.68 |
| cuBLAS / cuBLASLt | `libcublas.so.12`, `libcublasLt.so.12`, 양쪽 12.6.1.4, `cublas_api.h`, `cublasLt.h` 존재 |
| Native CUDA 연산 | `sm_61_intrinsics.hpp`에 signed `__dp4a`, `cuda_bf16.h` 존재 |
| C++ 도구 | `g++` 11.4.0, `cmake` 존재 |
| TensorRT | 시스템 C++ 헤더와 `libnvinfer.so.10.3.0` 존재 |
| 추가 Python 패키지 | `torchao`, `bitsandbytes`, `triton`, `tensorrt`, `torch_tensorrt`, `onnx`, `tensorrt_llm`, `ninja` 모두 `.venv-vlm`에서 발견되지 않음 |
| 확장 빌드 도구 | `torch.utils.cpp_extension` 존재, Ninja 실행 파일 미발견. 설치된 소스에서 JIT `load()`의 Ninja 요구 및 `BuildExtension`의 `use_ninja=False` 경로 확인 |

CUDA 디스패치 등록 여부는 API 접근 가능성을 판단하는 정보이며 특정 입력 형상의 실행 성공이나 속도를 보장하지 않는다.

| 설치된 PyTorch 연산 | 직접 커널 등록 결과 | M=1 실험 적합성 |
| --- | --- | --- |
| `aten::_int_mm`, `aten::_int_mm.out` | CPU, CUDA | M=1 직접 호출 실패 실측. 두 연산 모두 같은 CUDA 구현의 행 수 제한 적용 |
| `aten::_weight_int8pack_mm` | CPU 등록, CUDA 미등록 | 고정 W8A16 GPU 경로로 직접 사용 불가 |
| `aten::_scaled_mm` | CPU, CUDA | 설치된 Meta 구현은 FP8/FP4 입력을 요구한다. PyTorch 2.8 CUDA 소스의 장치 검사도 SM 8.7을 지원 범위에 포함하지 않는다 |
| `quantized::linear_dynamic` | CPU 등록, CUDA 미등록 | 기존 동적 양자화 Linear API를 CUDA W8A8로 직접 사용 불가 |
| `quantized::linear`, `quantized::linear_prepack` | QuantizedCPU, QuantizedCUDA | cuDNN 구현이 등록됐다. `linear`의 스키마는 양자화 입력·packed weight·명시적 출력 scale/zero point를 요구한다. BF16 출력 및 입력별 동적 scale의 기존 W8A8과 다른 API이며 M=1, 채널별 scale 지원과 실제 실행 미확인 |
| `aten::mm`, `aten::mm.dtype` | CUDA | 일반 `mm`의 `out_dtype`는 FP16/BF16 입력에 대한 FP32 출력을 지원한다. INT8→INT32 GEMM을 지정할 수 있는 이 API의 지원 근거는 확인되지 않았다 |

PyTorch 2.8의 `_int_mm_out_cuda`에는 첫 입력의 행 수가 16보다 큰 조건과 오른쪽 행렬의 열 수가 8의 배수라는 조건이 있다. 따라서 단순히 `W_int8 @ x_int8.T`로 바꿔도 오른쪽 열 수 1에서 제한을 만족하지 못한다. 제한 검사를 수정하는 접근은 실험 대상에서 제외한다. [PyTorch 2.8.0 CUDA Blas.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/Blas.cpp#L943-L987) · [torch.mm](https://docs.pytorch.org/docs/2.8/generated/torch.mm.html)

### 환경 확인에 사용한 조회 방법

프로젝트 루트에서 기존 Python으로 `torch.__version__`, `torch.version.cuda`, `torch.version.git_version` 및 `torch._C._dispatch_has_kernel_for_dispatch_key(op, key)`를 조회했다. key는 `CPU`, `CUDA`, `QuantizedCPU`, `QuantizedCUDA`, `Meta`를 사용했다. `torch._C._dispatch_dump_table(op)`와 `torch._C._dispatch_find_schema_or_throw(op, '').schema()`로 양자화 Linear 등록 위치와 스키마를 확인했다. `importlib.util.find_spec()`로 선택 패키지 설치 여부를 확인했다.

```bash
./.venv-vlm/bin/python -B - <<'PY'
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path('src/vlm').resolve()))
from common import configure_environment
configure_environment(offline=True)
import torch

print(torch.__version__, torch.version.cuda, torch.version.git_version)
ops = ('aten::_int_mm', 'aten::_int_mm.out', 'aten::_weight_int8pack_mm',
       'aten::_scaled_mm', 'quantized::linear_dynamic', 'quantized::linear',
       'quantized::linear_prepack', 'aten::mm', 'aten::mm.dtype')
for op in ops:
    print(op, {key: torch._C._dispatch_has_kernel_for_dispatch_key(op, key)
               for key in ('CPU', 'CUDA', 'QuantizedCPU', 'QuantizedCUDA', 'Meta')})
for op in ('quantized::linear', 'quantized::linear_prepack', 'quantized::linear_dynamic'):
    print(torch._C._dispatch_find_schema_or_throw(op, '').schema())
    print(torch._C._dispatch_dump_table(op))
for module in ('torchao', 'bitsandbytes', 'triton', 'tensorrt', 'torch_tensorrt',
               'onnx', 'tensorrt_llm', 'ninja', 'torch.utils.cpp_extension'):
    print(module, importlib.util.find_spec(module) is not None)
PY
```

```bash
/usr/local/cuda/bin/nvcc --version
g++ --version
command -v cmake
command -v ninja
cat /usr/local/cuda/version.json
rg -n 'func: _int_mm|func: _weight_int8pack_mm|func: _scaled_mm' .venv-vlm/lib/python3.10/site-packages/torchgen/packaged/ATen/native/native_functions.yaml
rg -n 'def meta__int_mm|def meta__weight_int8pack_mm|def meta_scaled_mm' .venv-vlm/lib/python3.10/site-packages/torch/_meta_registrations.py
rg -n 'cublasGemmEx\(|cublasLtMatmulAlgoGetHeuristic\(' /usr/local/cuda/include/{cublas_api.h,cublasLt.h}
rg -n '__dp4a\(' /usr/local/cuda/include/sm_61_intrinsics.hpp
```

## 2. M=1 W8A8 연산 후보

### 후보 A · cuBLAS `cublasGemmEx` 및 `cublasLtMatmul` 직접 호출 (우선 추천)

공식 CUDA 12.6 cuBLAS 문서는 양쪽 피연산자의 `CUDA_R_8I`, `CUBLAS_COMPUTE_32I` 누산, `CUDA_R_32I` 출력 조합을 명시한다. `cublasGemmEx`에서 INT32 계산을 사용하려면 입력 주소가 4바이트 단위로 정렬되고 두 leading dimension이 4의 배수여야 한다. cuBLASLt의 일반 column-major IMMA 경로는 추가로 TN 전치 조합과 `m`, `k` 및 leading dimension의 4배수 조건을 요구한다. [cuBLAS 12.6.2 GemmEx](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublasgemmex) · [cuBLASLt Matmul](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublasltmatmul)

PyTorch에서 행 우선으로 준비한 `W_q[2048, 6144]`와 `x_q[1, 6144]`를 column-major 규약에 맞춰 아래처럼 해석하면 결과를 위한 가짜 행이 필요 없다. PyTorch의 M=1은 BLAS의 `n=1`에 해당한다.

| 항목 | BLAS에 전달할 값 |
| --- | --- |
| 계산 | `C = W_q × x_q^T` |
| `m, n, k` | `2048, 1, 6144` |
| A | row-major 가중치 저장소를 column-major `[6144, 2048]`로 해석, `transa=CUBLAS_OP_T`, `lda=6144` |
| B | row-major 입력 저장소를 column-major `[6144, 1]`로 해석, `transb=CUBLAS_OP_N`, `ldb=6144` |
| C (또는 C/D) | `[2048, 1]` column-major INT32 출력, `ldc=2048` (`ldd=2048`), 결과를 `[1, 2048]`로 해석 |
| 스케일 | INT32 `alpha=1`, `beta=0`, 출력 복원에서 FP32 입력·가중치 scale 적용 |

이 구성은 문서의 명시적 정렬·차원 조건을 충족할 수 있다. Orin의 cuBLAS 12.6.1.4에서 `n=1`에 대해 실제 알고리즘이 제공되는지, 내부 타일 처리와 Tensor Core 사용 여부 및 실행 지연은 GPU 실험에서 확인한다. PyTorch 2.8의 `int8_gemm`도 cuBLASLt INT8/INT32 연산을 이용한다. 새로운 호출은 공식 BLAS API에서 전치·layout·leading dimension과 상태 코드를 직접 관리하는 별도 경로다. [PyTorch 2.8.0 CUDABlas.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/cuda/CUDABlas.cpp#L1947-L2039)

실험 순서는 다음과 같이 설계한다.

1. `cublasGemmEx`를 먼저 시험한다. 기존 `.venv-vlm`의 Python 표준 라이브러리 `ctypes`로 설치된 `libcublas.so.12`에 접근하거나, 작은 CUDA C ABI 공유 라이브러리를 사용한다. 함수의 `argtypes`, `restype`, 데이터 타입 enum, 포인터 및 반환 상태를 설치 헤더와 대조한다. handle 생성 및 Stream 연결은 측정 전 수행한다.
2. cuBLASLt에서 동일한 TN column-major layout을 사용한다. `CUBLAS_COMPUTE_32I`, INT32 scale 및 출력 형식으로 Matmul descriptor를 만들고 `cublasLtMatmulAlgoGetHeuristic`의 반환 후보를 확인한다. 고정 workspace 한도, 정렬 조건, 알고리즘 상태·workspace 요구량을 기록하고 검사에 성공한 후보를 Warm-up 전에 선택한다. 알고리즘이 제공되지 않거나 GPU 실행이 실패하면 그 상태를 저장한다.
3. 사전 준비된 INT8 입력과 가중치로 정수 내적을 먼저 검증한 후 입력 동적 양자화와 BF16 복원을 연결한다. PyTorch CUDA Tensor의 주소를 사용하고 `torch.cuda.current_stream()`과 같은 CUDA Stream에서 연산을 수행한다. 출력·workspace를 미리 할당하며 Tensor 수명을 보장한다.

추가 Python 패키지는 필요하지 않다. 첫 `ctypes` 호출의 구현 난이도는 낮음~중간, cuBLASLt의 layout·알고리즘·workspace 관리는 중간으로 판단한다. 정수 GEMM 자체가 지원되더라도 기존 FP32 scale 두 개를 곱하고 BF16으로 변환하는 epilogue는 별도 CUDA 연산으로 설계한다. cuBLASLt의 INT8 입력/INT32 누산/INT32 출력 조합은 비기본 epilogue를 지원하지 않는다고 명시돼 있다. [cuBLASLt 12.6.2 지원 조합](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublasltmatmul)

### 후보 B · CUDA `__dp4a` 기반 M=1 전용 INT8 GEMV

CUDA의 signed `__dp4a`는 네 쌍의 INT8 값을 곱해 INT32에 누산한다. PTX의 `dp4a.s32.s32`는 SM 6.1 이상을 지원하며 Orin의 SM 8.7이 해당한다. 설치된 CUDA 헤더에도 signed 정수 overload가 존재한다. [CUDA 12.6 Integer Intrinsics](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html) · [PTX dp4a](https://docs.nvidia.com/cuda/archive/12.6.2/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a)

설계는 출력 채널별로 warp 또는 thread block이 `W_q[n, :]`와 `x_q[0, :]`의 정수 내적을 나눠 계산하고 warp/block 감소 연산으로 INT32 합을 만드는 방식이다. K=6144는 4의 배수이고 행 우선 가중치의 각 행이 연속적이므로 4바이트 단위 읽기를 계획할 수 있다. 가중치·입력 주소의 정렬을 검증하고 마지막 감소 연산을 수행한 thread에서 FP32 scale을 적용한 뒤 BF16으로 기록한다. 정수 내적 검증용 출력 경로와 BF16 융합 출력 경로를 모두 설계한다. 가중치 크기, 출력 채널 수에 따른 warp 배치, 입력 재사용, 읽기 대역폭과 실제 점유율을 확인해야 한다.

M=1에 대응하는 커널을 직접 구성할 수 있는 점이 장점이다. `__dp4a` 자체는 Tensor Core 명령이 아니며 이 방법의 대역폭 및 지연 개선은 미검증이다. 추가 Python 패키지 없이 `nvcc -arch=sm_87`과 기존 C++ 컴파일러로 빌드할 수 있는 설계이며 실제 컴파일·실행은 후속 검증 대상이다. 난이도는 cuBLAS 호출보다 높으므로 후보 A의 정수 실행 여부와 비용을 먼저 확인하고, 후보 A를 사용할 수 없거나 충분한 비교가 필요할 때 독립적인 M=1 구현으로 활용한다.

## 3. 양자화·복원 호출 비용 감소 설계

기존 `quantize_rows`는 FP32 변환, 절댓값, 최대값 감소, scale 계산, 0 scale 처리, 나눗셈, 반올림, clamp 및 INT8 변환을 여러 Tensor 연산으로 수행한다. 06-G의 비용 진단에는 이 호출·중간 저장 비용이 포함됐을 수 있다. 다음 구성은 해당 비용을 줄이는 실험 후보이며 성능 예측값은 부여하지 않는다.

| 방법 | 구현 및 비교 방법 |
| --- | --- |
| 입력 양자화 융합 | 하나의 CUDA block이 6144개 BF16 원소의 최대 절댓값을 FP32로 감소하고, block 공유 scale을 이용해 INT8을 직접 기록한다. 0 입력에서는 scale을 1로 유지한다. 중간 FP32 Tensor 생성과 scale의 호스트 접근을 줄인다 |
| 출력 복원 융합 | 각 출력의 INT32 합을 FP32로 변환한 뒤 `(sum × input_scale) × weight_scale[n]`을 계산하고 BF16으로 기록하는 한 커널을 사용한다. `__dp4a`에서는 마지막 감소 직후 동일 연산을 수행하는 버전도 비교한다 |
| 고정 버퍼 및 호출 구조 | 입력 INT8 6144 bytes, FP32 scale 4 bytes, INT32 결과 8192 bytes, BF16 결과 4096 bytes, cuBLAS workspace를 사전 준비한다. 같은 Stream에서 재사용하며 Python에서 CUDA 호출 세 개를 관리하는 구성과 CUDA C ABI 함수 한 번에서 연결하는 구성을 비교한다 |
| CUDA Graph | 수치·실행 검증을 마친 고정 형상 경로에 `torch.cuda.CUDAGraph`를 적용해 host 제출 비용의 영향을 측정한다. 입력 주소를 고정하고 replay 전에 새 활성값을 채운다. 실제 요청에 필요한 입력 복사가 포함된 시간과 capture 후 replay 시간을 별도 기록한다 |

융합에서도 기존 W8A8의 FP32 scale, round-to-nearest-even, [-127, 127] 범위, BF16 출력과 연산 순서를 유지한다. 초기 검증에는 fast-math를 적용하지 않고 입력의 정확한 INT8 코드와 scale을 기존 PyTorch 구현과 대조한다. 최대값 감소 뒤의 동적 scale은 매 요청 다시 계산한다. 영벡터, 양·음수와 반올림 경계값에 대한 동작도 확인해야 한다. CUDA Graph는 고정 주소의 실행을 replay해 호스트 작업 제출을 줄일 수 있으며 capture 지원·효과는 실측한다. [PyTorch 2.8 CUDA Graph 설명](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs)

## 4. W8A8과 W8A16 (INT8 weight-only)

| 항목 | W8A8 | W8A16 |
| --- | --- | --- |
| 저장 가중치 | INT8, 출력 채널별 FP32 scale | 동일한 INT8 가중치·scale 사용 가능 |
| 실제 활성값 | 매 호출 INT8 동적 양자화 | BF16 또는 FP16 유지 |
| 누산 | 정수 내적의 INT32 결과 | 가중치의 정수 코드를 부동소수점으로 해석해 FP32 등으로 누산 |
| 복원 | 입력·가중치 scale 적용 후 BF16 | 가중치 scale 적용 후 BF16 |
| 주요 실험 관점 | 양자화 호출 및 중간 저장 비용, 정수 내적 속도 | 가중치 읽기 감소 가능성, 부동소수점 내적과 역양자화 비용 |
| 수치 특성 | 입력과 가중치 양자화 오차 | 가중치 양자화 오차와 부동소수점 누산·반올림 오차 |

`[2048, 6144]`의 BF16 가중치는 24 MiB이고 INT8 가중치는 12 MiB이며 출력 채널별 FP32 scale은 8 KiB이다. M=1에서는 가중치를 출력 채널별로 한 번 읽는 GEMV가 가능하므로 읽는 가중치의 저장 크기를 줄이는 방식이 의미 있는 비교 후보다. 실제 메모리 트래픽은 캐시, 내부 형식 변환 및 커널 구현에 따라 달라질 수 있다. [PyTorch TorchAO GPU 양자화 튜토리얼](https://docs.pytorch.org/tutorials/unstable/gpu_quantization_torchao_tutorial.html)

### 후보 C · W8A16 참조 및 전용 CUDA GEMV

- **Eager 참조** — `W_bf16 = (W_q.float() * weight_scale).to(torch.bfloat16)` 후 `torch.nn.functional.linear(x, W_bf16)`로 연산할 수 있다. 기존 환경에서 사용할 수 있는 수치·비용 비교 후보다. 매 호출 역양자화하면 24 MiB BF16 가중치 및 FP32 중간 Tensor를 만드는 비용이 발생한다. 역양자화를 사전에 끝내면 BF16 가중치가 상주하므로 양자화 가중치 기반 GPU 읽기 절감 효과를 측정할 수 없다.
- **융합 W8A16 GEMV** — 출력 채널별 `acc = Σ float(x[k]) × float(W_q[n,k])`를 FP32로 누산하고 `acc × weight_scale[n]`을 BF16으로 변환한다. per-output-channel scale이 해당 출력의 K 전체에서 동일하므로 마지막 곱으로 이동할 수 있다. 이 연산의 내적은 부동소수점 방식이며 INT8 정수 내적용 `__dp4a`를 그대로 적용하지 않는다. 원본 INT8 가중치를 직접 읽어 별도 전체 BF16 가중치 Tensor 생성을 줄이는 설계다. 정확성 비교는 FP32 또는 FP64 수학 참조와 BF16으로 먼저 복원한 가중치 참조를 각각 기록한다. 두 참조의 반올림 위치가 다를 수 있다.

설치된 `aten::_weight_int8pack_mm`에는 CUDA 직접 커널이 없다. 따라서 완전한 W8A16 가속 후보는 전용 CUDA GEMV이며 구현 난이도는 중간~높음이다. 후보 C는 활성값 양자화를 없애므로 W8A8과 독립된 실험으로 분류한다. 기존 `.venv-vlm`과 CUDA 툴체인을 사용하며 추가 패키지는 필요하지 않다.

### 외부 런타임·라이브러리의 지원 근거

| 후보 | 공식 지원 근거 및 현재 환경 판단 |
| --- | --- |
| TorchAO | `Int8WeightOnlyConfig`, `Int8DynamicActivationInt8WeightConfig`가 각각 가중치 전용 및 동적 활성값 INT8을 정의한다. 현재 설치돼 있지 않고 Triton도 없으므로 PyTorch 2.8·aarch64·SM 8.7의 호환 버전과 실제 M=1 커널을 별도 확인해야 한다. [TorchAO 양자화 API](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html) |
| bitsandbytes | INT8 Linear 계열이 존재하나 설치되지 않았다. 공식 설치 가이드는 Jetson L4T에서 일반 aarch64 wheel의 CUDA ABI 호환 문제가 있어 전용 빌드가 필요하다고 설명한다. INT8 Linear의 실제 M=1 처리 경로는 별도로 검증해야 한다. [bitsandbytes 설치 가이드](https://huggingface.co/docs/bitsandbytes/main/en/installation) |
| TensorRT 10.3 | 시스템 C++ API가 존재한다. 문서상 WoQ 가속은 INT4에서 지원된다. INT8 Q/DQ의 scale은 설치된 `NvInfer.h`에서 빌드 시점 상수 조건을 요구하므로 기존 동적 W8A8과 같은 경로를 직접 구성하기 어렵다. 고정 scale 또는 별도 plugin은 새로운 구현 조건이며 현재 탐색에서는 우선순위가 낮다. [TensorRT 10.3 개발자 가이드](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/pdf/TensorRT-Developer-Guide.pdf) |
| TensorRT-LLM | INT8 가중치 및 INT8 활성값 선택을 제공한다. 조사한 공식 지원 표는 Ampere SM80/86 및 TensorRT 10.11을 포함하고 현 SM87·TensorRT 10.3 구성의 지원을 확정할 근거는 부족하다. 설치되지 않은 라이브러리이며 기존 환경만을 쓰는 실험에는 적합하지 않다. [수치 정밀도](https://nvidia.github.io/TensorRT-LLM/reference/precision.html) · [지원 표](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) |

## 5. 추천 및 단일 레이어 실험 설계

**최초 조사에서 추천한 첫 후보는 `cublasGemmEx`의 INT8/INT32 TN layout을 직접 검증하고, `cublasLtMatmul`로 같은 논리 형상을 비교하는 W8A8이었다.** 기존 도구로 구현 가능하며, 기존 06-G와 같은 양자화 수학을 유지한 상태에서 패딩 제거의 효과를 비교할 수 있다. 후보 B는 BLAS가 `n=1` 실행을 지원하지 않거나 출력 복원 융합을 비교할 때 사용할 수 있는 실제 M=1 GEMV 설계다. 후보 C는 활성값 양자화 비용에 민감한 조건에서 독립적으로 비교할 W8A16 후보다.

| 당시 계획한 실험 순서 | 확인 목표 | 추가 의존성 · 구현 난이도 |
| --- | --- | --- |
| 1. `cublasGemmEx` | 준비된 INT8 입력과 가중치로 `n=1` 정수 연산·정확성 확인 | 없음, Python `ctypes` 또는 CUDA C ABI · 낮음~중간 |
| 2. `cublasLtMatmul` | 같은 형상의 실행 가능한 heuristic 알고리즘·workspace·속도 확인 | 없음, 기존 CUDA 헤더 · 중간 |
| 3. 동적 양자화·복원 연결 | Eager Tensor 연산과 CUDA 융합 연산의 일반 전체 경로 지연 비교 | 없음, CUDA C++ · 중간 |
| 4. `__dp4a` GEMV | 패딩 없는 정수 내적 및 복원 융합 비교 | 없음, CUDA C++ · 중간~높음 |
| 5. W8A16 GEMV | INT8 가중치와 BF16 활성값에서 부동소수점 누산 경로 비교 | 없음, CUDA C++ · 중간~높음 |

`torch.utils.cpp_extension.load()`는 현재 Ninja가 없어 그대로 사용하기 어렵다. 최초 구현 설계에서는 `ctypes`를 사용하고 CUDA 커널이 필요한 경우 프로젝트 `build/`에 `nvcc -O3 -arch=sm_87 --shared -Xcompiler -fPIC`로 C ABI 공유 라이브러리를 생성하는 방법을 권장한다. 라이브러리에서는 CUDA Stream 및 원본 Tensor 주소를 전달받고 커널과 cuBLAS의 실행·오류를 호출자에게 반환한다. 라이브러리·빌드 산출물·결과 파일은 프로젝트 내부에 둔다. 해당 명령은 당시 빌드 옵션의 설계이며 전용 CUDA 커널은 구현·컴파일·실행하지 않았다. 이후 `cublasGemmEx` 직접 호출은 `ctypes`로 구현해 검증했다.

### 정확성 및 실행 검증

1. 06-G와 동일한 seed 42, CUDA 표준정규 BF16 가중치·입력, N=2048, K=6144, M=1, bias 없음 및 양자화 범위를 사용해 단일 레이어를 준비한다. 기존 양자화 함수를 재사용해 입력·가중치 INT8 코드와 scale을 생성한다.
2. W8A8의 N개 INT32 합을 CPU INT32 내적 및 06-G M=32 경로의 첫 행과 비교한다. 최대 절댓값은 `6144 × 127² = 99,096,576`으로 INT32 범위 내다. 새 입력은 항상 `[1, 6144]`, 출력은 `[1, 2048]`이고 중간 입력 패딩은 사용하지 않는다. BLAS 내부 타일링 및 커널 특성은 별도 프로파일로 확인한다.
3. 기존과 같은 FP32 scale 순서로 BF16 복원값을 대조하고 BF16 Linear 기준 MAE, RMSE, 최대 절대 오차, relative L2 error, 유한값 여부를 기록한다. 정수 결과의 정확한 일치를 조건으로 삼고 FP32 연산 순서 또는 BF16 반올림 차이를 기록한다. W8A16은 고정 INT8 가중치 및 BF16 입력의 고정밀 수학 참조와 eager 복원 참조를 사용하고 별도의 오차 기록을 남긴다.
4. 고정 입력 외에 영벡터, 부호가 바뀐 입력, 크기가 다른 입력, INT8 코드 [-127, 127]의 극단값, 반올림 경계값 및 원래 입력 재호출을 검증한다. 입력별 동적 scale 재계산, 버퍼 재사용, 출력 덮어쓰기 및 포인터·형상·dtype·장치를 확인한다. 입력에 비유한 값이 포함되는 경우의 처리 규약도 확인한다.
5. 일반 SSH에서 cuBLAS 상태 코드, heuristic 결과, CUDA 커널 실행·동기화 오류와 GPU 출력 검증을 기록한다. 실제 수행한 GPU 커널이나 Tensor Core 명령을 확인하려면 시간 벤치마크와 별도로 CUDA profiler 또는 사용 가능한 도구로 추적한다. 등록된 CUDA 함수나 컴파일된 명령만으로 실행 가속을 판정할 수 없다.

### 지연 시간 및 메모리 측정 설계

| 측정 | 구성 |
| --- | --- |
| 일반 벤치마크 | 같은 실행의 BF16 Linear, M=1 W8A8 전체, 융합 W8A8 전체, 선택한 W8A16 전체. `cublasGemmEx`, cuBLASLt, `__dp4a` 후보의 준비된 행렬곱 단독 시간은 각자 기록한다 |
| 비교 조건 | 06-G의 M=32 전체·버퍼 재사용 결과를 보존한다. 직접 비교가 필요한 경우 향후 승인된 실험에서 동일 실행 내부의 BF16 및 기존 경로를 재측정한다 |
| 반복 | 경로별 Warm-up 20회, 라운드당 100회, 3라운드(정방향·역방향·정방향). 묶음 전후 CUDA 동기화와 `perf_counter_ns`를 사용해 호출당 묶음 평균 및 그 세 값의 중앙값 기록 |
| 측정 경계 | 가중치 사전 양자화·BLAS handle·descriptor·알고리즘 선정·고정 버퍼 할당·그래프 capture 비용은 각각 준비 단계에 기록. 전체 경로는 매 입력의 양자화와 scale 계산부터 BF16 출력까지 포함. W8A16은 입력 양자화 없음 |
| 독립 단계 진단 | 필요 시 일반 벤치마크 이후의 별도 묶음으로 입력 양자화, 행렬곱, 출력 복원 및 Graph replay 비교. 독립 시간을 합산하거나 전체 경로 기여율로 해석하지 않는다 |
| 메모리 및 환경 | 가중치·scale·입력/출력·workspace 저장 크기, CUDA Allocated/Reserved 및 peak(외부 CUDA 할당은 별도 기록), GPU와 라이브러리 버전, 확인 가능한 전력 모드·클럭·온도, 실행 순서 기록 |

수치 일치와 M=1 실행을 먼저 통과한 구성에 대해 일반 전체 경로 지연 시간을 같은 실행의 BF16과 비교한다. 결과에는 성공·실패 단계, 라이브러리 상태 코드, 실제 논리 형상, dtype, Stream, workspace 및 알고리즘 정보, 원본 배치 시간, 속도비와 오류 지표를 남긴다. 기존 `results/vlm/int8_linear_check/` 원본을 보존하고 후속 무패딩 실험의 신규 결과 경로를 사용한다.

## 최초 조사 당시 검증 결과, 미확인 항목 및 한계

- **확인 완료** — 설치 PyTorch 2.8.0·CUDA 12.6의 버전, 디스패치 등록·연산 스키마 및 Meta 구현, cuBLAS/cuBLASLt 12.6.1.4와 CUDA C++ 도구 및 헤더, TensorRT 10.3.0, 추가 패키지 부재를 조회했다. 공식 문서의 정수 GEMM 타입·layout·정렬 조건을 비교했고 `m=2048, n=1, k=6144`에 적용할 수 있는 구성을 설계했다. 공개 CUDA `dp4a`의 SM 8.7 적용 근거 및 별도 W8A16 설계를 확인했다.
- **미확인** — `n=1`의 실제 cuBLAS·cuBLASLt 실행 및 heuristic, Tensor Core 사용, 전용 GEMV 컴파일 및 GPU 정확성, 새 입력과 scale 처리, CUDA Graph capture 지원, 모든 후보의 전체 지연·메모리·실제 모델 품질이다. 이번 조사에서 새 GPU 벤치마크를 생성하지 않았다.
- **잠재적 위험** — 정렬·stride·전치 오류, Stream 및 버퍼 수명·동시 이용 문제, cuBLAS workspace 및 allocator 외부 메모리, FP32 반올림과 BF16 변환 차이, GPU 캐시·클럭·온도 변동 및 구현 버전별 지원 제약이다. 외부 패키지 설치, 시스템 변경, 전체 모델 교체는 수행하지 않았다.

## 후속 검증 진행 상황 (2026-12-20 현지 시간, 완료)

Lab 06-H의 첫 후보인 `cublasGemmEx`를 구현하고 일반 SSH의 Jetson Orin에서 검증했다. 두 형상·두 Stream·여섯 입력의 24개 CPU INT32 비교와 36개 cuBLAS API 호출이 모두 성공했다. BF16 Linear, M=32 패딩 INT8, M=1 무패딩 INT8의 행렬곱 비교도 일반 SSH GPU에서 완료했다. 측정 전후 INT32 정확 일치 및 BF16 허용 오차 검증을 통과했다. 같은 일반 벤치마크 실행의 호스트 포함 중앙값은 BF16 0.33032222 ms, INT8 M32 0.182468215 ms, INT8 M1 0.37279644 ms였다. 호스트 포함 및 CUDA Event 중앙값에서 모두 M1이 M32보다 약 2.04배 오래 걸렸다. 위 조사 당시 미확인 항목 중 해당 정수 실행, Stream 검증 및 준비된 행렬곱 단독 시간 비교를 완료했다. 후속 Nsight Compute 수집으로 두 INT8 경로의 실제 커널과 launch 구성을 확인했다. 두 INT8 경로는 서로 다른 커널을 실행했고 M1의 단일 커널 진단 시간도 더 길었다. Tensor Core 사용 여부와 내부 병목의 인과관계는 미확인이다. 무패딩 M=1 전체 W8A8 경로, 다른 후보 및 실제 모델 적용은 미검증 항목으로 남겼다. [Lab 06-H 실제 결과 및 측정 설계](README.md#lab-06-h-무패딩-m1-int8-gemm-실행-검증) · [Nsight Compute 분석](#06-h-nsight-compute-실제-실행-경로-분석)

## 06-H INT8 실행 경로 조사 및 명령 준비

**상태 · 소스 및 설치 환경 조사, 프로파일링 명령 준비·커널 추적 및 기존 보고서 분석 완료 (2026-12-20 현지 시간 수집)**

[성공 벤치마크 원본](../../../results/vlm/int8_m1_gemmex_benchmark/run-pznyj8v7/result.json)에서 M1이 M32보다 호스트 포함 및 CUDA Event 모두 약 2.04배 오래 걸렸다. 동일 입력 코드의 INT32 결과는 정확히 일치했다. 이 차이를 조사하기 위해 두 경로의 라이브러리 호출 설정을 소스에서 대조하고 실제 CUDA 커널을 기존 보고서에서 확인했다.

### API·전치·메모리 배치·알고리즘 설정 대조

[벤치마크 소스](../../../src/vlm/int8_m1_gemmex_benchmark.py)의 호출과 원본 Tensor 정보를 설치된 PyTorch 2.8.0의 공개 v2.8.0 소스와 대조했다. M32는 `_int_mm_out_cuda`에서 `cublasCommonArgs`를 통해 행 우선 출력의 전치에 맞춰 피연산자 순서를 변경한 뒤 `int8_gemm`을 호출한다. 아래 M32의 BLAS 값은 해당 소스와 실제 JSON의 shape·stride를 이용한 정적 도출값이다. 설치된 wheel의 런타임 인자 및 내부 알고리즘은 API 로그로 확인할 예정이다. [PyTorch Blas.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/Blas.cpp#L59-L178) · [`_int_mm_out_cuda`](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/Blas.cpp#L943-L983) · [`int8_gemm`](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/cuda/CUDABlas.cpp#L1947-L2037)

| 항목 | M32 패딩 | M1 무패딩 |
| --- | --- | --- |
| Python 호출 | `torch._int_mm(padded, weight_int.T, out=output)` | `ctypes` 경유 `Cublas.gemm` |
| BLAS API | `cublasLtMatmul` (공개 소스 CUDA 분기) | `cublasGemmEx` |
| 입력 shape / stride | [32, 6144] / [6144, 1] | [1, 6144] / [6144, 1] |
| 가중치 shape / stride (호출자) | [6144, 2048] / [1, 6144] (전치 view) | [2048, 6144] / [6144, 1] |
| INT32 출력 shape / stride | [32, 2048] / [2048, 1] | [1, 2048] / [2048, 1] |
| BLAS m, n, k | 2048, 32, 6144 | 2048, 1, 6144 |
| BLAS A 원본 / layout | 가중치 공유 저장소, column-major [6144, 2048] | 동일 |
| BLAS B 원본 / layout | 패딩 입력, column-major [6144, 32] | 입력, column-major [6144, 1] |
| BLAS C/D layout | column-major [2048, 32], C와 D 동일 버퍼 | C column-major [2048, 1] |
| transa / transb | T / N | T / N |
| lda / ldb / ldc | 6144 / 6144 / 2048 (ldd=2048) | 6144 / 6144 / 2048 |
| 피연산자 / 계산 / 출력 | CUDA_R_8I / CUBLAS_COMPUTE_32I / CUDA_R_32I | 동일 |
| alpha / beta | INT32 1 / 0 (host scalar) | INT32 1 / 0, 명시적 HOST pointer mode |
| 알고리즘 인자 | CUDA 분기에서 `algo=nullptr`, 라이브러리 선택 | `CUBLAS_GEMM_DEFAULT=-1`, 라이브러리 선택 |
| workspace 인자 | CUDA 분기에서 `nullptr, 0` | 별도 workspace 지정 없음, handle의 라이브러리 관리 |
| Stream / handle | PyTorch 현재 Stream 및 cuBLASLt handle | 별도 재사용 cuBLAS handle에 동일 기본 Stream 연결 |

M32의 전치 view 생성은 측정 전에 끝났고, 가중치 저장소 12 MiB는 M1과 공유한다. 외부 입력·출력 저장 크기는 M32 192 KiB / 256 KiB, M1 6 KiB / 8 KiB이다. 두 경로의 소스상 BLAS 전치와 leading dimension은 동일하다. 이후 커널 추적에서 수집 범위 내 변환·복사용 독립 커널 결과가 없음을 확인했다. 실제 내부 workspace 크기, 런타임 알고리즘 ID 및 내부 타일 구성은 미확인이다. 형상 차이와 API 차이가 동시에 존재하므로 각 요인의 인과적 기여를 현재 결과에서 분리할 수 없다.

### 기존 프로파일링 도구 조사 결과

| 도구 | 조사 당시 설치 환경 확인 | 당시 확인 계획 |
| --- | --- | --- |
| Nsight Compute | `/usr/local/cuda/bin/ncu`, 버전 2024.3.1.0 (build 34702747), PATH에는 없음 | NVTX 범위의 커널명·launch 수·grid/block·`gpu__time_duration.sum`, 지원 시 추가 INT8 Tensor 명령 카운터 |
| Nsight Systems / nvprof | PATH에서 미발견, 확인한 CUDA bin 및 NVIDIA 도구 경로에서 nsys 미발견 | 현재 확보된 도구 우선 사용 |
| PyTorch Profiler | 기존 `.venv-vlm`에 `torch.profiler`, `torch.autograd.kineto_available() == True`, NVTX 모듈 존재 | CUPTI CUDA activity 추적 시 커널명·개별 duration·호스트 제출 확인 가능성 |
| CUPTI | `/usr/local/cuda/lib64/libcupti.so.2024.3.1` 및 CUDA 12.6 CUPTI 패키지 존재 | 실제 activity 수집 가능 여부는 미실행 |
| tegrastats | `/usr/bin/tegrastats` | 보조적인 GPU·EMC·온도 관측 |

`ncu --version` 및 `--help`의 NVTX, metric, CSV, export/import, cache/clock 옵션을 확인했다. 설치된 Nsight Compute section 파일에 `gpu__time_duration.sum`과 INT8 관련 `sm__inst_executed_pipe_tensor_op_imma` 계열 지표가 있다. 이후 일반 사용자 수집은 권한 문제로 실패했으며 관리자 권한으로 수집된 기존 보고서에서 커널명·launch 구성·시간을 확인했다. INT8 Tensor 명령 카운터의 실제 지원·수집 여부는 미확인이다. [Lab 04 TF32 추적](../../yolo_benchmark.md#tf32-커널-추적)에서 동일 장치의 Nsight Compute 사용 이력이 있다. 조사 당시 `/proc/driver/nvidia/params`에는 `RmProfilingAdminOnly: 1`이 기록돼 있었다. 실제 일반 사용자 CUPTI 및 Nsight Compute 권한 오류와 관리자 수집 결과는 아래 분석에 기록했다.

조회에 사용한 명령은 다음과 같다. CUDA 연산이나 프로파일링은 실행하지 않았다.

```bash
command -v nsys ncu nvprof tegrastats
/usr/local/cuda/bin/ncu --version
/usr/local/cuda/bin/ncu --help
dpkg-query -W '*nsight*' '*cupti*'
ls -l /usr/local/cuda/lib64/libcupti*
rg -n 'gpu__time_duration|sm__inst_executed_pipe_tensor_op_imma' /opt/nvidia/nsight-compute/2024.3.1/sections
rg -i 'profil|restrict' /proc/driver/nvidia/params
./.venv-vlm/bin/python -B - <<'PY'
import sys
sys.path.insert(0, "src/vlm")
from common import configure_environment
configure_environment(offline=True)
import torch
print(torch.__version__, torch.version.cuda)
print(torch.autograd.kineto_available())
print(torch.profiler.__file__, torch.cuda.nvtx.__file__)
print(torch.ops.aten._int_mm.out._schema)
print(torch._C._dispatch_has_kernel_for_dispatch_key("aten::_int_mm.out", "CUDA"))
PY
```

### 일반 SSH 실행 명령 (최초 준비 당시 재현 절차)

아래 명령은 최초 준비 당시의 재현 절차이며 실행 완료 상태와 실제 수집 조건은 아래 Nsight Compute 분석에 기록했다. 기존 벤치마크의 `experiment()`를 재사용해 입력·검증·handle 설정을 동일하게 유지한다. 임시 실행 파일에서 `measure_paths`를 교체하여 기존 일반 타이밍 루프 대신 경로별 Warm-up 이후 선택한 INT8 호출 한 번을 추적한다. 전후 정확성 검증은 기존 코드가 수행하며 진단 결과와 보고서를 `results/vlm/int8_m1_gemmex_profile/`에 보관한다.

```bash
cd /home/linux/jetson-edge-ai-lab
mkdir -p results/vlm/int8_m1_gemmex_profile
profile_dir=$(mktemp -d "$PWD/results/vlm/int8_m1_gemmex_profile/run-XXXXXXXX")
mkdir -p "$profile_dir/tmp"
export TMPDIR="$profile_dir/tmp"
export PYTORCH_TUNABLEOP_ENABLED=0

cat > "$profile_dir/profile_paths.py" <<'PY'
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src/vlm"))
from common import configure_environment
configure_environment(offline=True)
import torch
import int8_m1_gemmex_benchmark as benchmark

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("api", "trace", "ncu"))
parser.add_argument("path", choices=("int8_m32", "int8_m1"))
args = parser.parse_args()
directory = Path(__file__).resolve().parent
prefix = directory / f"{args.mode}-{args.path}"
result = {
    "command": sys.orig_argv,
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "diagnostic_only": True,
    "mode": args.mode,
    "path": args.path,
    "status": "FAIL",
    "torch_version": torch.__version__,
    "torch_git_version": torch.version.git_version,
    "cuda_build": torch.version.cuda,
    "warmup_per_path": benchmark.WARMUP,
    "profiled_calls": 1,
}

def profile_paths(torch, operations, stream, result):
    for operation in operations.values():
        for _ in range(benchmark.WARMUP):
            operation()
    stream.synchronize()
    result["stage"] = "진단 호출"

    if args.mode == "trace":
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]) as profiler:
            with torch.profiler.record_function(args.path):
                operations[args.path]()
                stream.synchronize()
        profiler.export_chrome_trace(str(prefix) + ".json.trace")
    else:
        torch.cuda.nvtx.range_push(args.path)
        try:
            operations[args.path]()
            stream.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()

benchmark.measure_paths = profile_paths
try:
    if torch.__version__ != "2.8.0" or torch.version.cuda != "12.6":
        raise RuntimeError("PyTorch 2.8.0 및 CUDA 12.6 필요")
    device = torch.device("cuda:0")
    with torch.cuda.device(device), torch.inference_mode():
        result["gpu"] = torch.cuda.get_device_name(device)
        result["compute_capability"] = torch.cuda.get_device_capability(device)
        benchmark.experiment(torch, device, result)
    result["status"] = "COMPLETED"
except Exception as error:
    result.update(error_type=type(error).__name__, error=str(error))
    raise
finally:
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    with Path(str(prefix) + ".metadata.json").open("x") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
PY
```

1. API 호출 로깅은 별도 프로세스에서 두 경로의 형상과 알고리즘·workspace 정보가 실제 로그에 나타나는지 확인한다. 준비와 검증에서도 GEMM이 호출되므로 로그의 API 이름과 m/n/k로 경로를 확인한다. 로그에서 확인 가능한 항목만 기록한다. [CUDA 12.6.2 cuBLAS logger](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublasloggerconfigure) · [cuBLASLt logging](https://docs.nvidia.com/cuda/archive/12.6.2/cublas/index.html#cublaslt-logging)

```bash
CUBLAS_LOGINFO_DBG=1 CUBLAS_LOGDEST_DBG="$profile_dir/cublas.log" \
CUBLASLT_LOG_LEVEL=5 CUBLASLT_LOG_FILE="$profile_dir/cublaslt.log" \
./.venv-vlm/bin/python -B "$profile_dir/profile_paths.py" api int8_m32 \
  > "$profile_dir/api.stdout.log" 2>&1
rg -i 'gemmex|ltmatmul|algo|workspace|transa|transb' "$profile_dir"/*.log
```

2. CUPTI 기반 PyTorch Profiler의 CUDA activity 수집을 확인한다. 두 경로를 각각 별도 프로세스로 실행하고 trace에서 실제 GPU kernel event의 이름, 개수, duration(Chrome trace의 us 단위)을 확인한다. 외부 ctypes cuBLAS 호출의 activity가 누락되거나 CPU 이벤트만 기록될 경우 해당 경로의 커널 추적은 미확인으로 남긴다.

```bash
for path in int8_m32 int8_m1; do
  ./.venv-vlm/bin/python -B "$profile_dir/profile_paths.py" trace "$path" \
    > "$profile_dir/trace-$path.log" 2>&1
done
./.venv-vlm/bin/python -B - "$profile_dir" <<'PY'
import json
import sys
from pathlib import Path

for trace in sorted(Path(sys.argv[1]).glob("trace-*.json.trace")):
    events = json.loads(trace.read_text())["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    print(trace.name, "kernel count:", len(kernels))
    for event in kernels:
        print(event["name"], event.get("dur"), "us")
PY
```

3. Nsight Compute에서는 NVTX push/pop의 기본 도메인 범위 이름 뒤에 `/`를 붙여 해당 호출이 제출한 모든 커널을 수집한다. 먼저 설치 도구와 metric 제공 여부를 조회한다. 명령에서 `--clock-control none` 및 `--cache-control none`을 사용한다. 설치된 section 경로와 프로젝트 내부 임시 경로를 사용하며, 외부 저장소 또는 잠금 파일이 필요하다는 오류가 발생하면 그 경로를 확인해 승인 후 진행한다.

```bash
ncu=/usr/local/cuda/bin/ncu
sections=/opt/nvidia/nsight-compute/2024.3.1/sections
"$ncu" --version > "$profile_dir/ncu-version.txt"
"$ncu" --config-file off --section-folder "$sections" \
  --query-metrics --query-metrics-mode all > "$profile_dir/ncu-metrics.txt" 2>&1
rg 'gpu__time_duration.sum|sm__inst_executed_pipe_tensor_op_imma|sm__ops_path_tensor_src_int8' \
  "$profile_dir/ncu-metrics.txt"
```

```bash
for path in int8_m32 int8_m1; do
  "$ncu" --config-file off --section-folder "$sections" \
    --clock-control none --cache-control none --nvtx --nvtx-include "$path/" \
    --metrics gpu__time_duration.sum --export "$profile_dir/ncu-$path" \
    ./.venv-vlm/bin/python -B "$profile_dir/profile_paths.py" ncu "$path" \
    > "$profile_dir/ncu-$path.log" 2>&1
  "$ncu" --config-file off --import "$profile_dir/ncu-$path.ncu-rep" \
    --page raw --csv > "$profile_dir/ncu-$path.csv"
done
```

`gpu__time_duration.sum` 컬럼의 단위를 CSV 헤더에서 확인한다. 커널명, grid/block 크기, 호출 개수와 시간을 기록하고 필요하면 조회에서 실제 지원이 확인된 INT8 Tensor 명령 카운터를 별도 진단 실행에 추가한다. Tensor Core 관련 카운터가 실행된 커널에서 유효한 값으로 수집되는지 확인하며, 미지원·권한 오류·누락은 미확인으로 기록한다. 실제 병목은 커널과 메모리·실행 지표를 함께 검토하며 커널명이나 API 이름만으로 확정하지 않는다.

프로파일러 instrumentation, kernel replay 및 로깅이 실행 조건에 영향을 줄 수 있다. 여기서 얻은 개별 커널 시간 및 호스트 제출 시간을 일반 벤치마크 중앙값이나 속도비 계산에 포함하지 않는다. 특히 trace 커널 시간과 Nsight Compute replay 시간을 각각의 진단 값으로 다룬다.

### 프로파일링 명령 준비 당시 검증 결과 및 당시 미확인 항목

- **확인 완료** — 원본의 dtype·shape·stride·storage 공유 및 M1 호출 인자, 공개 PyTorch 2.8.0 CUDA 분기의 M32 호출 설정, 설치 도구·라이브러리·프로파일러 모듈 및 옵션을 조회했다.
- **당시 미확인** — 실제 로그 인자, 커널 activity 수집과 권한, 알고리즘 ID, 실제 커널 시간, INT8 Tensor Core 실행 및 병목. 위 명령의 Bash 문법과 내장 Python 구문을 검사했다. 이후 일반 SSH의 권한 오류 및 Nsight Compute 실제 커널 추적 결과를 아래에 반영했다.
- **잠재적 위험** — 도구의 카운터 권한, 외부 ctypes 호출 activity 누락, 프로파일러 replay·커널 캐시 영향, 공개 소스와 설치 wheel 간 빌드 차이, GPU 상태 변동.

## 06-H Nsight Compute 실제 실행 경로 분석

### 수집 조건 및 보고서 확인 방법

사용자가 일반 SSH에서 `sudo`로 수집한 두 보고서를 기존 Nsight Compute CLI로 열었다. [수집 원본 디렉터리](../../../results/vlm/int8_m1_gemmex_profile/run-21GGam2h/)에는 두 `.ncu-rep`, 로그, 실행 스크립트 및 metadata JSON이 있다. 수집은 2026-12-20 현지 시간 21:52~21:53에 진행했다. 보고서의 session에서 Nsight Compute 2024.3.1.0 (build 34702747), CUDA 12.6, Orin SM 8.7, SM 8개를 확인했다. metadata의 PyTorch 버전은 2.8.0, cuBLAS는 12.6.1.4 (`cublasGetVersion` 120601)이다.

| 조건 | 기록 |
| --- | --- |
| 프로파일링 대상 | 기존 [벤치마크](../../../src/vlm/int8_m1_gemmex_benchmark.py)의 준비된 INT8 행렬곱 호출, 경로별 별도 프로세스 |
| 호출 횟수 | 모든 비교 경로를 각각 20회 Warm-up 후 동기화, 선택한 INT8 호출 1회 수집 |
| NVTX 범위 | `int8_m32/`, `int8_m1/` |
| 수집 명령 옵션 | `--config-file off --section-folder /opt/nvidia/nsight-compute/2024.3.1/sections --clock-control none --cache-control none --nvtx --nvtx-include <경로>/ --metrics gpu__time_duration.sum --export <보고서 경로>` |
| 대상 Python 명령 | `.venv-vlm/bin/python -B <수집 디렉터리>/profile_paths.py ncu <경로>` |
| 수집 패스 수 | 각 커널 1 pass (로그 및 `profiler__replayer_passes`) |
| 정확성 | 두 metadata 모두 `COMPLETED`, 수집 전후 BF16 허용 오차·양쪽 INT32 CPU 참조 일치·패딩 출력 0 검증 `PASS`, 버퍼 주소 유지 |

수집 명령 옵션은 보고서의 `--page session`에 기록된 실제 인자를 확인한 것이다. `--clock-control none`, `--cache-control none`으로 수집했으므로 로그에는 클럭 및 캐시 상태에 따른 결과 변동 경고가 있다. GPU 전력 모드·실제 실행 중 클럭·온도는 별도 기록을 확보하지 못했다.

기존 보고서는 다음 읽기 전용 명령으로 확인했다. raw CSV의 `Kernel Name` 전체 표시와 단위 행, `launch__*`, `gpu__time_duration.sum` 및 모든 지표 이름을 비교하고 session에서 수집 명령을 대조했다.

```bash
profile_dir="$PWD/results/vlm/int8_m1_gemmex_profile/run-21GGam2h"
for path in int8_m32 int8_m1; do
  TMPDIR="$profile_dir/tmp" /usr/local/cuda/bin/ncu --config-file off \
    --import "$profile_dir/ncu-root-$path.ncu-rep" \
    --page raw --csv --print-kernel-base demangled
  TMPDIR="$profile_dir/tmp" /usr/local/cuda/bin/ncu --config-file off \
    --import "$profile_dir/ncu-root-$path.ncu-rep" --page session
done
```

일반 사용자 CUPTI trace는 두 경로 모두 `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES (35)`로 CUDA activity가 누락되어 kernel count 0을 기록했다. 일반 사용자 M32 Nsight Compute 로그에도 root 권한 요구 경고가 있었다. 관리자 권한으로 수집한 로그에서는 두 보고서 생성이 확인된다. 이번 보고서 읽기에서는 `--section-folder`가 import 모드에서 허용되지 않아 해당 옵션을 제거했다. 사용자 Documents 아래 기본 section 배치가 실패했으나 도구가 설치된 section으로 대체하여 두 보고서의 raw/session 출력을 모두 정상 반환했다. 추가 GPU 수집, 관리자 권한 사용 및 시스템 변경은 수행하지 않았다.

### 실제 커널 및 GPU 실행 시간

두 보고서에는 대상 NVTX 범위의 커널 결과가 각각 1개씩 있다. 전체 demangled 커널 이름은 다음과 같다.

- M32 — `void Kernel2<cutlass_80_tensorop_i16832gemm_s8_64x64_64x6_tn_align16>(Params)`
- M1 — `void gemmSN_kernel_int32<256, 32, 4, 8, 8, 1, 1, 1, cublasGemvTensorStridedBatched<const signed char>, cublasGemvTensorStridedBatched<const int>, cublasGemvTensorStridedBatched<int>>(cublasGemmSmallNParams<T9, T10, T11, int>)`

| 경로 | 수집 커널 수 | Grid (x, y, z) | Block (x, y, z) | 전체 block 수 | 전체 thread 수 | `gpu__time_duration.sum` (µs) | 환산 (ms) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| M32 | 1 | (8, 4, 1) | (128, 1, 1) | 32 | 4,096 | 521.280 | 0.521280 |
| M1 | 1 | (256, 1, 1) | (256, 1, 1) | 256 | 65,536 | 879.488 | 0.879488 |

raw CSV의 시간 단위는 `us`이며 각 보고서의 단일 커널에서 avg/min/max/sum이 같은 값이었다. M1/M32 시간비는 이 수집에서 1.68717배이다. [M32 보고서](../../../results/vlm/int8_m1_gemmex_profile/run-21GGam2h/ncu-root-int8_m32.ncu-rep) · [M1 보고서](../../../results/vlm/int8_m1_gemmex_profile/run-21GGam2h/ncu-root-int8_m1.ncu-rep)

기존 일반 벤치마크의 중앙값은 호스트 포함 BF16 0.33032222 ms, M32 0.182468215 ms, M1 0.37279644 ms (M1/M32 2.0431배), CUDA Event M32 0.1814551973 ms, M1 0.3711337662 ms (M1/M32 2.0453배)이다. 일반 벤치마크는 100회 묶음의 호출당 평균 6개에서 구한 중앙값이고 위 Nsight Compute 시간은 별도 프로세스의 단일 커널 진단값이다. 양쪽 측정에서 M1의 시간이 더 길게 관측됐다. 프로파일링 시간과 시간비는 일반 벤치마크 통계, 실서비스 지연·속도비 계산에서 제외한다. [기존 벤치마크 기록](README.md#행렬곱-실측-결과)

### 기존 호출 설정과 관측된 실행 경로

기존 소스 분석에서 M32는 `torch._int_mm`의 CUDA 분기에서 `cublasLtMatmul`을 사용하며, M1은 `cublasGemmEx`를 직접 호출한다. 두 구성은 BLAS 기준 m=2048, k=6144, TN 전치, INT8 입력/INT32 누산·출력, leading dimension 6144/6144/2048을 공유한다. n은 각각 32와 1이다. 두 방법 모두 라이브러리의 알고리즘 선택을 사용한다(M32 `algo=nullptr`, M1 `CUBLAS_GEMM_DEFAULT`).

보고서에서 M32는 이름에 `cutlass_80_tensorop_i16832gemm_s8_64x64_64x6_tn_align16`이 포함된 GEMM 구현, M1은 `gemmSN_kernel_int32`, `cublasGemmSmallNParams`, `cublasGemvTensorStridedBatched`가 포함된 작은 n을 위한 정수 GEMM/GEMV 계열 구현을 실행했다. 두 호출 구성에서 서로 다른 커널 구현 및 launch 구성이 선택됐음을 확인했다. 수집 범위에는 추가 변환·복사·감소용 독립 커널 결과가 없었다. 커널 내부의 실제 타일·데이터 이동·감소 처리 및 라이브러리 알고리즘 ID·workspace 크기는 미확인이다. 현재 디렉터리에 cuBLAS/cuBLASLt API 로깅 결과가 없어 M32의 런타임 descriptor와 알고리즘 인자 대조는 소스 기반 분석으로 남는다.

### M1 지연의 관측 사실과 가능한 원인

| launch 지표 | M32 | M1 |
| --- | ---: | ---: |
| `launch__registers_per_thread` | 90 | 56 |
| `launch__shared_mem_per_block` (Kbyte/block) | 50.176 | 17.408 |
| `launch__waves_per_multiprocessor` | 1.33 | 8 |
| `sm__maximum_warps_per_active_cycle_pct` (이론적 occupancy, %) | 25.000000 | 66.666667 |

- **확인된 사실** — M1은 논리적으로 계산해야 할 출력이 M32의 1/32이면서 grid의 block 수는 8배, 총 thread 수는 16배이고 Waves Per SM도 더 크다. M1은 thread당 레지스터 및 block당 공유 메모리 요구량이 더 적고 이론적 occupancy는 더 높다. 이론적 occupancy는 launch 자원 제한으로부터 얻은 값이며 실제 active warp 비율과 GPU 활용률은 수집되지 않았다. 두 경로는 12 MiB의 같은 형상·dtype 가중치를 사용한다. 일반 벤치마크 및 단일 커널 보고서 모두 M1의 지연이 길다.
- **가설** — M1에서 선택된 small-N 구현의 여러 block에 걸친 작업 분할, 스케줄링, 커널 내부의 데이터 이동이나 감소 작업이 지연에 영향을 줄 수 있다. 가중치의 출력 행 간 재사용과 산술 집약도 차이, global memory 접근 효율 및 연산 파이프라인 차이도 후보이다. 실제 DRAM/L2 읽기량·대역폭, stall, 동기화, 명령 실행 지표가 없어 각 가설의 기여도를 확정할 수 없다. 형상과 API가 동시에 달라졌으므로 어느 요인이 커널 선택과 지연 차이를 유발했는지 독립적으로 확인되지 않았다.

### Tensor Core 사용 판정과 한계

M32의 이름에 `tensorop`과 `i16832gemm_s8`이 포함되어 Tensor Core용으로 구성된 구현일 가능성을 뒷받침한다. M1의 이름은 small-N 정수 커널을 나타낸다. 수집 명령의 명시적 지표는 `gpu__time_duration.sum`이며, raw CSV에는 시간·장치 속성·launch 정보·이론적 occupancy 등이 있다. 두 보고서 모두 `sm__inst_executed_pipe_tensor_op_imma` 계열, `sm__ops_path_tensor_src_int8` 계열 등 실행된 INT8 Tensor Core 명령·연산 수를 직접 입증하는 카운터가 없다. M1의 `dp4a` 사용을 입증할 명령 실행 지표도 없다. 따라서 현재 수집 지표 기준 Tensor Core 사용 여부는 **M32 미확인, M1 미확인**으로 판정한다.

추가 정보가 필요한 항목은 런타임 API/알고리즘·workspace 기록, INT8 Tensor 명령 실행 수, 실제 occupancy와 SM/연산 파이프라인 처리율, 메모리 계층별 트래픽·대역폭과 warp stall, 실행 중 클럭 상태이다. 현재 보고서의 분석 범위는 커널 단위 시간과 launch 특성이며 위 항목은 미확인 상태로 탐색을 마무리했다.

### 검증 결과, 미확인 항목 및 잠재적 위험

- **확인 완료** — 기존 보고서 두 개의 raw/session import, NVTX 범위 및 전체 커널 이름, grid/block, 시간 단위·실측값, launch 지표와 수집 전후 정확성 기록. 두 보고서에 대한 SHA-256 대조로 원본 보존을 확인했다.
- **미확인** — 런타임 알고리즘 ID·workspace, INT8 Tensor Core 및 `dp4a` 실행 여부, 상세 병목과 지연 차이의 인과관계, 전체 W8A8 및 실제 모델 성능.
- **잠재적 위험** — 단일 호출 진단값의 대표성, 프로파일러의 계측 영향, 제어되지 않은 클럭·캐시·온도 변동, 다른 API 및 형상의 영향이 혼재한 비교.

### 탐색 완료 및 다음 단계

06-G의 W8A8·32행 패딩 전체 경로는 버퍼 재사용으로 개선됐으나 같은 실행의 BF16보다 느렸다. 06-H의 무패딩 M=1 정수 행렬곱은 24/24 정확성 비교를 통과했고, 같은 일반 벤치마크 실행에서 BF16 및 M32보다 느렸다. 현재 구현의 전체 모델 적용은 보류했다. 두 INT8 경로의 서로 다른 실제 커널을 확인했으며 프로파일링 시간은 별도 진단값으로 기록했다.

이번 결론은 기존 Jetson Orin 환경, 고정 합성 `down_proj` 형상, 선택한 W8A8 구현과 준비된 행렬곱의 측정 조건에 한정한다. INT8 전반 및 모델의 추가 최적화 가능성은 미확인이다. Lab 06 전체는 진행 중이며 다음 단계는 전체 VLM 성능 개선 후보 선정이다. 구체적인 후보는 아직 미선정이다.
