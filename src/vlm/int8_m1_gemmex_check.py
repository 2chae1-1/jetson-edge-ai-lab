"""Lab 06-H: cublasGemmEx로 무패딩 M=1 INT8/INT32 정수 행렬곱 검증."""

import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import tempfile

from common import PROJECT_ROOT, configure_environment, project_path
from int4_linear_check import DEVICE, K, N, SEED, check_tensor, tensor_info


RESULT_DIR = PROJECT_ROOT / "results/vlm/int8_m1_gemmex_check"
LIBRARY = Path("/usr/local/cuda/lib64/libcublas.so.12")
SHAPES = {"small": (16, 32), "target": (N, K)}

# 설치된 CUDA 12.6의 cublas_api.h 및 library_types.h에 정의된 값.
CUBLAS_OP_N = 0
CUBLAS_OP_T = 1
CUBLAS_POINTER_MODE_HOST = 0
CUBLAS_COMPUTE_32I = 72
CUBLAS_GEMM_DEFAULT = -1
CUDA_R_8I = 3
CUDA_R_32I = 10


class Cublas:
    """CUDA 12.6 cuBLAS C ABI를 별도 빌드 없이 호출한다."""

    def __init__(self):
        self.library = ct.CDLL(str(LIBRARY))
        pointer, integer = ct.c_void_p, ct.c_int
        signatures = {
            "cublasCreate_v2": [ct.POINTER(pointer)],
            "cublasDestroy_v2": [pointer],
            "cublasGetVersion_v2": [pointer, ct.POINTER(integer)],
            "cublasSetPointerMode_v2": [pointer, integer],
            "cublasSetStream_v2": [pointer, pointer],
            "cublasGetStream_v2": [pointer, ct.POINTER(pointer)],
            "cublasGemmEx": [
                pointer, integer, integer, integer, integer, integer,
                pointer, pointer, integer, integer, pointer, integer, integer,
                pointer, pointer, integer, integer, integer, integer,
            ],
        }
        for name, argtypes in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = argtypes
            function.restype = integer
        for name in ("cublasGetStatusName", "cublasGetStatusString"):
            function = getattr(self.library, name)
            function.argtypes = [integer]
            function.restype = ct.c_char_p

    def call(self, records, name, *args):
        status = getattr(self.library, name)(*args)
        status_name = self.library.cublasGetStatusName(status)
        message = self.library.cublasGetStatusString(status)
        record = {
            "api": name, "code": status,
            "name": status_name.decode() if status_name else None,
            "message": message.decode() if message else None,
        }
        records.append(record)
        if status != 0:
            raise RuntimeError(f"{name}: {record['name']} ({status}) {record['message']}")

    def gemm(self, records, handle, weight, inputs, output):
        n, k = weight.shape
        # row-major W[N,K]를 column-major A[K,N]으로 읽고 전치한다.
        # B[K,1]과 C[N,1]은 같은 저장소를 각각 [1,K], [1,N]으로 사용한다.
        alpha, beta = ct.c_int32(1), ct.c_int32(0)
        self.call(
            records, "cublasGemmEx", handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n, 1, k, ct.byref(alpha), ct.c_void_p(weight.data_ptr()), CUDA_R_8I, k,
            ct.c_void_p(inputs.data_ptr()), CUDA_R_8I, k, ct.byref(beta),
            ct.c_void_p(output.data_ptr()), CUDA_R_32I, n,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT,
        )


def make_inputs(torch, n, k):
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    weight = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=generator)
    original = torch.randint(-127, 128, (1, k), dtype=torch.int8, generator=generator)
    # 큰 양·음의 누산(목표 형상에서 FP32로 정확히 표현할 수 없는 값 포함)을 검사한다.
    weight[0].fill_(127)
    weight[0, 0] = 126
    weight[1] = -weight[0]
    inputs = {
        "original": original,
        "zero": torch.zeros_like(original),
        "negative": -original,
        "positive_limit": torch.full_like(original, 127),
        "negative_limit": torch.full_like(original, -127),
        "original_again": original,
    }
    weight_int32 = weight.to(torch.int32)
    # K * 127**2 < 2**31이므로 CPU INT32 정수 내적은 오버플로 없이 정확하다.
    references = {
        name: sample.to(torch.int32) @ weight_int32.T
        for name, sample in inputs.items()
    }
    return weight, inputs, references


def compare_output(torch, actual, expected):
    difference = actual.to(torch.int64) - expected.to(torch.int64)
    mismatches = torch.nonzero(difference != 0)
    result = {
        "exact_int32_match": mismatches.size(0) == 0,
        "mismatched_elements": mismatches.size(0),
        "max_abs_difference": difference.abs().max().item(),
        "reference_min": expected.min().item(), "reference_max": expected.max().item(),
        "output_min": actual.min().item(), "output_max": actual.max().item(),
    }
    if mismatches.size(0):
        index = mismatches[0, 1].item()
        result["first_mismatch"] = {
            "output_channel": index, "reference": expected[0, index].item(),
            "actual": actual[0, index].item(),
        }
    return result


def verify_stream(torch, device, stream, blas, handle, weight_cpu, inputs_cpu, references, result):
    n, k = weight_cpu.shape
    result["stage"] = "CUDA Tensor 및 cuBLAS Stream 준비"
    with torch.cuda.stream(stream):
        weight = weight_cpu.to(device)
        samples = {name: sample.to(device) for name, sample in inputs_cpu.items()}
        inputs = torch.empty((1, k), dtype=torch.int8, device=device)
        output = torch.full((1, n), -123456789, dtype=torch.int32, device=device)
        snapshots = {name: torch.empty_like(output) for name in samples}
        tensors = {"weight": weight, "input": inputs, "output": output}
        check_tensor(weight, (n, k), torch.int8, device)
        check_tensor(inputs, (1, k), torch.int8, device)
        check_tensor(output, (1, n), torch.int32, device)
        result["tensors"] = {
            name: {**tensor_info(tensor), "stride": list(tensor.stride()),
                   "address_mod_4": tensor.data_ptr() % 4, "address_mod_16": tensor.data_ptr() % 16}
            for name, tensor in tensors.items()
        }
        if any(tensor.data_ptr() % 4 for tensor in tensors.values()):
            raise RuntimeError("cuBLAS INT8 주소 정렬 조건 불충족")

        current_stream = torch.cuda.current_stream(device).cuda_stream
        current_device = torch.cuda.current_device()
        result["current_device_index"] = current_device
        result["pytorch_stream"] = current_stream
        if current_device != device.index or current_stream != stream.cuda_stream:
            raise RuntimeError("현재 CUDA 장치 또는 Stream 불일치")
        calls = result["cublas_calls"]
        blas.call(calls, "cublasSetStream_v2", handle, ct.c_void_p(current_stream))
        assigned = ct.c_void_p()
        blas.call(calls, "cublasGetStream_v2", handle, ct.byref(assigned))
        result["cublas_stream"] = assigned.value or 0
        result["stream_match"] = result["cublas_stream"] == current_stream
        if not result["stream_match"]:
            raise RuntimeError("cuBLAS와 PyTorch의 CUDA Stream 불일치")

        pointers = (inputs.data_ptr(), output.data_ptr())
        # 같은 Stream에서 입력 갱신, GEMM, 출력 복사를 연속 제출한다.
        # 각 호출 사이에 명시적인 CPU/GPU 동기화는 수행하지 않는다.
        result["stage"] = "연속 GEMM 제출"
        try:
            for name, sample in samples.items():
                result["current_input"] = name
                inputs.copy_(sample)
                blas.gemm(calls, handle, weight, inputs, output)
                snapshots[name].copy_(output)
                result["submitted_inputs"].append(name)
        finally:
            # 실패했을 때도 제출된 CUDA 작업을 기다린 뒤 Tensor를 해제한다.
            try:
                stream.synchronize()
                result["stream_synchronized"] = True
            except Exception as error:
                result["synchronization_error"] = str(error)
                raise

        result["stage"] = "CPU 참조 대조"
        result.pop("current_input", None)
        result["buffer_pointers_stable"] = pointers == (inputs.data_ptr(), output.data_ptr())
        for name, snapshot in snapshots.items():
            check_tensor(snapshot, (1, n), torch.int32, device)
            result["checks"].append({"input": name, **compare_output(torch, snapshot.cpu(), references[name])})
        if not result["buffer_pointers_stable"] or not all(c["exact_int32_match"] for c in result["checks"]):
            raise RuntimeError("연속 호출의 INT32 출력 또는 버퍼 주소 검증 실패")
        result.update({"status": "PASS", "stage": "완료"})


def experiment(torch, device, result):
    result["stage"] = "cuBLAS 로딩 및 handle 준비"
    blas = Cublas()
    result["cublas_library"] = str(LIBRARY.resolve())
    calls = result["cublas_calls"] = []
    handle = ct.c_void_p()
    blas.call(calls, "cublasCreate_v2", ct.byref(handle))
    try:
        version = ct.c_int()
        blas.call(calls, "cublasGetVersion_v2", handle, ct.byref(version))
        result["cublas_version"] = version.value
        blas.call(calls, "cublasSetPointerMode_v2", handle, CUBLAS_POINTER_MODE_HOST)
        for name, (n, k) in SHAPES.items():
            result["stage"] = name
            case = result["cases"][name] = {
                "status": "FAIL", "weight_shape": [n, k], "input_shape": [1, k], "output_shape": [1, n],
                "blas_layout": {"m": n, "n": 1, "k": k, "lda": k, "ldb": k, "ldc": n},
                "max_abs_accumulator_bound": k * 127**2, "streams": {},
            }
            try:
                weight, inputs, references = make_inputs(torch, n, k)
                for mode in ("default", "non_default"):
                    stream_result = case["streams"][mode] = {
                        "status": "FAIL", "stage": "Stream 생성", "cublas_calls": [],
                        "submitted_inputs": [], "checks": [], "stream_synchronized": False,
                    }
                    try:
                        stream = (torch.cuda.default_stream(device) if mode == "default"
                                  else torch.cuda.Stream(device=device))
                        verify_stream(torch, device, stream, blas, handle, weight, inputs, references, stream_result)
                    except Exception as error:
                        stream_result.update({"error_type": type(error).__name__, "error": str(error)})
                if all(s["status"] == "PASS" for s in case["streams"].values()):
                    case["status"] = "PASS"
            except Exception as error:
                case.update({"error_type": type(error).__name__, "error": str(error)})
    finally:
        # 모든 일반 경로에서 각 Stream 동기화 후 handle을 해제한다.
        blas.call(calls, "cublasDestroy_v2", handle)
    if not all(case["status"] == "PASS" for case in result["cases"].values()):
        raise RuntimeError("일부 형상 또는 Stream에서 cublasGemmEx 검증 실패")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=RESULT_DIR)) / "result.json"
    result = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "command": sys.orig_argv,
        "working_directory": str(Path.cwd()), "python_version": platform.python_version(),
        "platform": platform.platform(), "status": "FAIL", "stage": "환경 확인",
        "int8_cuda_execution_success": False, "cases": {},
        "conditions": {
            "device": DEVICE, "seed": SEED, "rng_device": "cpu", "integer_range": [-127, 127],
            "shapes": {name: {"weight": [n, k], "input": [1, k], "output": [1, n]}
                       for name, (n, k) in SHAPES.items()},
            "distribution": "uniform integer with positive and negative boundary rows",
            "input_order": ["original", "zero", "negative", "positive_limit", "negative_limit", "original_again"],
            "input_dtype": "torch.int8", "weight_dtype": "torch.int8", "output_dtype": "torch.int32",
            "padding": False, "bias": False, "api": "cublasGemmEx",
            "cublas_library_requested": str(LIBRARY),
            "layout": "column-major, A views row-major weight as [K,N], B views input as [K,1], C as [N,1]",
            "transa": "CUBLAS_OP_T", "transb": "CUBLAS_OP_N",
            "compute_type": "CUBLAS_COMPUTE_32I", "matrix_type": "CUDA_R_8I", "output_type": "CUDA_R_32I",
            "pointer_mode": "CUBLAS_POINTER_MODE_HOST", "alpha_int32": 1, "beta_int32": 0,
            "algorithm": "CUBLAS_GEMM_DEFAULT", "stream_modes": ["default", "non_default"],
            "reference": "CPU INT32 matrix multiplication", "timing_enabled": False,
        },
    }
    try:
        if Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv-vlm").resolve():
            raise RuntimeError("프로젝트의 .venv-vlm Python이 필요합니다.")
        configure_environment(offline=True)
        import torch

        result.update({"torch_version": torch.__version__, "torch_git_version": torch.version.git_version,
                       "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()})
        if torch.__version__ != "2.8.0" or torch.version.cuda != "12.6" or not result["cuda_available"]:
            raise RuntimeError("PyTorch 2.8.0, CUDA 12.6 및 접근 가능한 GPU가 필요합니다.")
        device = torch.device(DEVICE)
        with torch.cuda.device(device), torch.inference_mode():
            result["gpu"] = torch.cuda.get_device_name(device)
            result["compute_capability"] = list(torch.cuda.get_device_capability(device))
            experiment(torch, device, result)
        result.update({"status": "COMPLETED", "stage": "완료", "int8_cuda_execution_success": True})
    except (Exception, KeyboardInterrupt) as error:
        result.update({"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        with output.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        print(f"{result['status']} | 결과: {output}", flush=True)


if __name__ == "__main__":
    main()
