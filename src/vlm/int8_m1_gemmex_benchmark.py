"""Lab 06-H: BF16 Linear, M=32 INT8, 무패딩 M=1 INT8 행렬곱 비교."""

import argparse
import ctypes as ct
from datetime import datetime, timezone
from functools import partial
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

from common import PROJECT_ROOT, configure_environment, project_path
from int4_linear_check import DEVICE, K, N, SEED, check_tensor, error_metrics, tensor_info
from int8_linear_check import ITERATIONS, PADDED_M, WARMUP, pad_input, quantize_rows
from int8_m1_gemmex_check import CUBLAS_POINTER_MODE_HOST, LIBRARY, Cublas, compare_output


RESULT_DIR = PROJECT_ROOT / "results/vlm/int8_m1_gemmex_benchmark"
ROUNDS = 6
BF16_RTOL = 0.01
BF16_ATOL = 0.05


class BenchmarkCublas(Cublas):
    """검증된 GEMM 인자를 공유하고 측정 중에는 성공 상태의 문자열 조회를 생략한다."""

    def call(self, records, name, *args):
        if records is not None:
            return super().call(records, name, *args)
        status = getattr(self.library, name)(*args)
        if status != 0:
            status_name = self.library.cublasGetStatusName(status)
            message = self.library.cublasGetStatusString(status)
            raise RuntimeError(f"{name}: {status_name} ({status}) {message}")


def measure(operation, stream, events, mode):
    stream.synchronize()
    if mode == "host":
        start = perf_counter_ns()
        for _ in range(ITERATIONS):
            operation()
        stream.synchronize()
        elapsed = (perf_counter_ns() - start) / 1_000_000
    else:
        start, end = events
        start.record(stream)
        for _ in range(ITERATIONS):
            operation()
        end.record(stream)
        end.synchronize()
        elapsed = start.elapsed_time(end)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"유효하지 않은 {mode} 묶음 시간: {elapsed}")
    return {"elapsed_ms": elapsed, "ms_per_call": elapsed / ITERATIONS}


def measure_paths(torch, operations, stream, result):
    result["stage"] = "Warm-up"
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    # Event의 지연 초기화도 본 측정 전에 완료한다.
    for event in events:
        event.record(stream)
    for operation in operations.values():
        for _ in range(WARMUP):
            operation()
    stream.synchronize()

    result["stage"] = "행렬곱 반복 측정"
    batches = result["timing_batches"] = []
    keys = list(operations)
    for index in range(ROUNDS):
        offset = index // 2
        order = keys[offset:] + keys[:offset]
        modes = ["host", "cuda_event"]
        if index % 2:
            order.reverse()
            modes.reverse()
        batch = {"round": index + 1, "order": order, "timing_order": modes, "measurements": {}}
        batches.append(batch)
        for key in order:
            measurements = batch["measurements"][key] = {}
            for mode in modes:
                measurements[mode] = measure(operations[key], stream, events, mode)

    summary = result["timing_summary"] = {}
    for mode in ("host", "cuda_event"):
        medians = {
            key: median(batch["measurements"][key][mode]["ms_per_call"] for batch in batches)
            for key in keys
        }
        summary[mode] = {
            "median_ms_per_call": medians,
            "speedup_bf16_over_m32": medians["bf16"] / medians["int8_m32"],
            "speedup_bf16_over_m1": medians["bf16"] / medians["int8_m1"],
            "speedup_m32_over_m1": medians["int8_m32"] / medians["int8_m1"],
        }


def tensor_details(tensor):
    return {**tensor_info(tensor), "stride": list(tensor.stride()),
            "address_mod_4": tensor.data_ptr() % 4, "storage_offset": tensor.storage_offset()}


def compare_bf16(torch, actual, reference):
    result = {"output": tensor_details(actual), "reference": tensor_details(reference)}
    actual_cpu = actual.cpu().double()
    metrics = error_metrics(torch, reference, actual_cpu)
    finite = torch.isfinite(reference) & torch.isfinite(actual_cpu)
    close = torch.isclose(actual_cpu, reference, rtol=BF16_RTOL, atol=BF16_ATOL) & finite
    mismatches = torch.nonzero(~close)
    result.update(metrics)
    result.update({
        "mismatched_elements": mismatches.size(0),
        "nonfinite_elements": int((~finite).sum().item()),
        "max_abs_difference": metrics["max_abs_error"],
        "within_tolerance": mismatches.size(0) == 0,
        "status": "PASS" if mismatches.size(0) == 0 else "FAIL",
    })
    if mismatches.size(0):
        index = mismatches[0, 1].item()
        expected, observed = reference[0, index].item(), actual_cpu[0, index].item()
        result["first_mismatch"] = {
            "output_channel": index,
            "reference": expected if math.isfinite(expected) else None,
            "actual": observed if math.isfinite(observed) else None,
            "allowed_abs_difference": BF16_ATOL + BF16_RTOL * abs(expected)
            if math.isfinite(expected) else None,
        }
    return result


def verify_outputs(torch, device, stream, operations, padded, outputs, reference_int, reference_bf16, result):
    # INT32 누산의 최대 절댓값(K * 127**2) 밖의 값으로 전체 출력 덮어쓰기를 검사한다.
    for output in outputs.values():
        output.fill_(-123456789)
    bf16 = operations["bf16"]()
    operations["int8_m32"]()
    operations["int8_m1"]()
    stream.synchronize()
    result["stream_synchronized"] = True
    result["output_tensors"] = {name: tensor_details(tensor)
                                for name, tensor in {"bf16": bf16, **outputs}.items()}
    check_tensor(bf16, (1, N), torch.bfloat16, device)
    check_tensor(outputs["int8_m32"], (PADDED_M, N), torch.int32, device)
    check_tensor(outputs["int8_m1"], (1, N), torch.int32, device)
    m32_cpu = outputs["int8_m32"].cpu()
    m1_cpu = outputs["int8_m1"].cpu()
    comparison_m32 = compare_output(torch, m32_cpu[:1], reference_int)
    comparison_m1 = compare_output(torch, m1_cpu, reference_int)
    for comparison, tensor in ((comparison_m32, m32_cpu), (comparison_m1, m1_cpu)):
        comparison["all_finite"] = bool(torch.isfinite(tensor).all().item())
        comparison["status"] = "PASS" if comparison["exact_int32_match"] and comparison["all_finite"] else "FAIL"
    padded_output_nonzero = torch.count_nonzero(m32_cpu[1:]).item()
    bf16_comparison = compare_bf16(torch, bf16, reference_bf16)
    result.update({
        "bf16": bf16_comparison,
        "int8_m32": comparison_m32,
        "int8_m1": comparison_m1,
        "int32_reference": tensor_details(reference_int),
        "int8_outputs_match": torch.equal(m32_cpu[:1], m1_cpu),
        "padded_input_rows_zero": not bool(torch.count_nonzero(padded[1:]).item()),
        "padded_output_rows_zero": padded_output_nonzero == 0,
        "padded_output_nonzero_elements": padded_output_nonzero,
        "padded_output_max_abs_difference": m32_cpu[1:].to(torch.int64).abs().max().item(),
        "all_outputs_finite": all(comparison["all_finite"]
                                  for comparison in (bf16_comparison, comparison_m32, comparison_m1)),
    })
    checks = {
        "bf16_finite": bf16_comparison["all_finite"],
        "bf16_within_tolerance": bf16_comparison["within_tolerance"],
        "int8_m32_exact": comparison_m32["exact_int32_match"],
        "int8_m1_exact": comparison_m1["exact_int32_match"],
        **{key: result[key] for key in ("int8_outputs_match", "all_outputs_finite",
                                        "padded_input_rows_zero", "padded_output_rows_zero")},
    }
    result["failed_checks"] = [name for name, passed in checks.items() if not passed]
    result["status"] = "FAIL" if result["failed_checks"] else "PASS"
    if result["failed_checks"]:
        raise RuntimeError(f"행렬곱 검증 실패: {', '.join(result['failed_checks'])}")


def experiment(torch, device, result):
    stream = torch.cuda.default_stream(device)
    with torch.cuda.stream(stream):
        result["stage"] = "합성 Tensor 및 고정 버퍼 준비"
        generator = torch.Generator(device=device).manual_seed(SEED)
        weight = torch.randn((N, K), generator=generator, device=device, dtype=torch.bfloat16)
        inputs = torch.randn((1, K), generator=generator, device=device, dtype=torch.bfloat16)
        weight_int, _ = quantize_rows(torch, weight)
        input_int, _ = quantize_rows(torch, inputs)
        padded = pad_input(torch, input_int)
        weight_transposed = weight_int.T
        outputs = {
            "int8_m32": torch.empty((PADDED_M, N), device=device, dtype=torch.int32),
            "int8_m1": torch.empty((1, N), device=device, dtype=torch.int32),
        }
        check_tensor(weight, (N, K), torch.bfloat16, device)
        check_tensor(inputs, (1, K), torch.bfloat16, device)
        check_tensor(weight_int, (N, K), torch.int8, device)
        check_tensor(input_int, (1, K), torch.int8, device)
        check_tensor(padded, (PADDED_M, K), torch.int8, device)
        check_tensor(outputs["int8_m1"], (1, N), torch.int32, device)
        check_tensor(outputs["int8_m32"], (PADDED_M, N), torch.int32, device)
        tensors = {
            "weight_bf16": weight, "input_bf16": inputs,
            "weight_int8": weight_int, "weight_int8_transposed": weight_transposed,
            "input_int8": input_int, "input_int8_padded": padded, **outputs,
        }
        pointers = {key: value.data_ptr() for key, value in tensors.items()}
        result["tensors"] = {key: tensor_details(value) for key, value in tensors.items()}
        if any(value.data_ptr() % 4 for value in (weight_int, input_int, outputs["int8_m1"])):
            raise RuntimeError("cuBLAS INT8 주소 정렬 조건 불충족")
        independent = [value.untyped_storage().data_ptr() for key, value in tensors.items()
                       if key != "weight_int8_transposed"]
        preparation_checks = result["preparation_checks"] = {
            "independent_tensor_storages": len(set(independent)) == len(independent),
            "weight_transpose_view": (
                tuple(weight_transposed.shape) == (K, N)
                and weight_transposed.stride() == (1, K)
                and weight_transposed.data_ptr() == weight_int.data_ptr()
            ),
            "padded_first_row_matches": torch.equal(padded[:1], input_int),
            "padded_input_rows_zero": not bool(torch.count_nonzero(padded[1:]).item()),
        }
        if not all(preparation_checks.values()):
            raise RuntimeError(f"행렬곱 입력 및 버퍼 준비 검증 실패: {preparation_checks}")

        result["stage"] = "CPU 참조 준비"
        reference_int = input_int.cpu().int() @ weight_int.cpu().int().T
        reference_bf16 = inputs.cpu().double() @ weight.cpu().double().T

        result["stage"] = "cuBLAS handle 및 Stream 준비"
        blas = BenchmarkCublas()
        calls = result["cublas_calls"] = []
        result["cublas_library"] = str(LIBRARY.resolve())
        handle = ct.c_void_p()
        initial_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        blas.call(calls, "cublasCreate_v2", ct.byref(handle))
        try:
            version = ct.c_int()
            blas.call(calls, "cublasGetVersion_v2", handle, ct.byref(version))
            result["cublas_version"] = version.value
            blas.call(calls, "cublasSetPointerMode_v2", handle, CUBLAS_POINTER_MODE_HOST)
            current_stream = torch.cuda.current_stream(device).cuda_stream
            blas.call(calls, "cublasSetStream_v2", handle, ct.c_void_p(current_stream))
            assigned = ct.c_void_p()
            blas.call(calls, "cublasGetStream_v2", handle, ct.byref(assigned))
            result["stream"] = {"pytorch": current_stream, "cublas": assigned.value or 0,
                                "match": current_stream == (assigned.value or 0) == stream.cuda_stream}
            if not result["stream"]["match"]:
                raise RuntimeError("cuBLAS와 PyTorch의 CUDA Stream 불일치")
            gemm = partial(blas.gemm, handle=handle, weight=weight_int,
                           inputs=input_int, output=outputs["int8_m1"])
            operations = {
                "bf16": partial(torch.nn.functional.linear, inputs, weight, None),
                "int8_m32": partial(torch._int_mm, padded, weight_transposed, out=outputs["int8_m32"]),
                "int8_m1": partial(gemm, calls),
            }
            # 실패한 실행과 동일한 초기 정책의 BF16 오차를 재현하고, 정확도 우선 정책으로
            # 전환한 뒤 동일 CPU 참조와 기존 허용 기준으로 다시 검증한다.
            result["stage"] = "BF16 초기 reduction 정책 진단"
            initial_bf16 = operations["bf16"]()
            stream.synchronize()
            check_tensor(initial_bf16, (1, N), torch.bfloat16, device)
            result["bf16_initial_policy_probe"] = {
                "allow_bf16_reduced_precision_reduction": initial_reduction,
                **compare_bf16(torch, initial_bf16, reference_bf16),
            }
            del initial_bf16
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            result["allow_bf16_reduced_precision_reduction"] = (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            )
            if result["allow_bf16_reduced_precision_reduction"]:
                raise RuntimeError("BF16 reduced-precision reduction 비활성화 실패")
            result["stage"] = "측정 전 CPU 참조 대조"
            verification = result["verification"] = {"before": {}}
            verify_outputs(torch, device, stream, operations, padded, outputs,
                           reference_int, reference_bf16, verification["before"])
            verification["before"]["buffer_pointers_stable"] = all(
                value.data_ptr() == pointers[key] for key, value in tensors.items()
            )
            if not verification["before"]["buffer_pointers_stable"]:
                verification["before"]["status"] = "FAIL"
                verification["before"]["failed_checks"].append("buffer_pointers_stable")
                raise RuntimeError("측정 전 고정 Tensor 주소 변경")
            measure_paths(torch, {**operations, "int8_m1": partial(gemm, None)}, stream, result)
            result["stage"] = "측정 후 CPU 참조 대조 및 버퍼 검사"
            verification["after"] = {}
            verify_outputs(torch, device, stream, operations, padded, outputs,
                           reference_int, reference_bf16, verification["after"])
            verification["buffer_pointers_stable"] = all(
                value.data_ptr() == pointers[key] for key, value in tensors.items()
            )
            if not verification["buffer_pointers_stable"]:
                raise RuntimeError("고정 Tensor 주소 변경")
        finally:
            try:
                stream.synchronize()
            finally:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial_reduction
                blas.call(calls, "cublasDestroy_v2", handle)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=RESULT_DIR)) / "result.json"
    result = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.orig_argv, "working_directory": str(Path.cwd()),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "status": "FAIL", "stage": "환경 확인", "int8_cuda_execution_success": False,
        "conditions": {
            "device": DEVICE, "seed": SEED, "rng_device": DEVICE, "distribution": "standard_normal",
            "weight_shape": [N, K], "input_shape": [1, K], "bias": False,
            "quantization": "symmetric per-row INT8 [-127,127], FP32 scale, prepared before timing",
            "blas_layout": {"m": N, "n": 1, "k": K, "lda": K, "ldb": K, "ldc": N,
                            "transa": "T", "transb": "N", "compute_type": "CUBLAS_COMPUTE_32I",
                            "algorithm": "CUBLAS_GEMM_DEFAULT", "alpha": 1, "beta": 0},
            "warmup_per_path": WARMUP, "iterations_per_batch": ITERATIONS, "rounds": ROUNDS,
            "stream": "default, sequential, same process",
            "weight_preparation_timed": False, "input_quantization_timed": False,
            "padding_timed": False, "output_restore_timed": False, "validation_timed": False,
            "host_timing": "perf_counter_ns, stream sync before start and after batch inside timer",
            "cuda_event_timing": "separate batch, same stream, start/end CUDA events",
            "profiler_enabled": False, "tunable_op_enabled": False,
            "bf16_cpu_reference": "FP64 dot product of BF16 operands",
            "bf16_rtol": BF16_RTOL, "bf16_atol": BF16_ATOL,
            "bf16_benchmark_reduced_precision_reduction": False,
            "bf16_initial_policy_probe_timed": False,
            "int32_output_verification_sentinel": -123456789,
            "int8_cpu_reference": "exact INT32 dot product of same prepared INT8 operands",
        },
        "timing_paths": {
            "bf16": "M=1 F.linear, reusable BF16 input/weight, output allocated each call",
            "int8_m32": "M=32 _int_mm.out, fixed zero-padded input, transposed weight view, reusable INT32 output",
            "int8_m1": "M=1 cublasGemmEx, fixed INT8 input/weight, reusable INT32 output/handle, status code checked per call",
        },
    }
    try:
        if Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv-vlm").resolve():
            raise RuntimeError("프로젝트의 .venv-vlm Python이 필요합니다.")
        configure_environment(offline=True)
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"
        import torch

        result.update({"torch_version": torch.__version__, "torch_git_version": torch.version.git_version,
                       "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()})
        if torch.__version__ != "2.8.0" or torch.version.cuda != "12.6" or not result["cuda_available"]:
            raise RuntimeError("PyTorch 2.8.0, CUDA 12.6 및 접근 가능한 GPU가 필요합니다.")
        device = torch.device(DEVICE)
        with torch.cuda.device(device), torch.inference_mode():
            result["gpu"] = torch.cuda.get_device_name(device)
            result["compute_capability"] = list(torch.cuda.get_device_capability(device))
            result["native_bf16"] = torch.cuda.is_bf16_supported(including_emulation=False)
            result["allow_bf16_reduced_precision_reduction"] = (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            )
            if not result["native_bf16"]:
                raise RuntimeError("네이티브 BF16 지원이 필요합니다.")
            experiment(torch, device, result)
        result.update({"status": "COMPLETED", "stage": "완료", "int8_cuda_execution_success": True})
        print(json.dumps(result["timing_summary"], indent=2), flush=True)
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
