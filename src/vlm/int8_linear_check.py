"""Lab 06-G: 합성 down_proj의 BF16과 W8A8 CUDA 단일 레이어 검증."""

import argparse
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


PADDED_M = 32
WARMUP = 20
ITERATIONS = 100
ROUNDS = 3
RESULT_DIR = PROJECT_ROOT / "results/vlm/int8_linear_check"


def quantize_rows(torch, tensor):
    """FP32 대칭 양자화. 영벡터에서도 scale은 양수로 유지한다."""
    values = tensor.float()
    scale = values.abs().amax(dim=1, keepdim=True) / 127
    scale = torch.where(scale > 0, scale, 1.0)
    quantized = (values / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def prepare_input(torch, inputs):
    quantized, scale = quantize_rows(torch, inputs)
    padded = torch.nn.functional.pad(quantized, (0, 0, 0, PADDED_M - inputs.size(0)))
    return padded, scale


def int8_linear(torch, inputs, weight_transposed, weight_scale):
    padded, input_scale = prepare_input(torch, inputs)
    accumulated = torch._int_mm(padded, weight_transposed)
    return (accumulated[:inputs.size(0)].float() * input_scale * weight_scale.T).to(torch.bfloat16)


def measure(torch, operation, device):
    torch.cuda.synchronize(device)
    start = perf_counter_ns()
    for _ in range(ITERATIONS):
        operation()
    torch.cuda.synchronize(device)
    elapsed_ms = (perf_counter_ns() - start) / 1_000_000
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise RuntimeError(f"유효하지 않은 묶음 시간: {elapsed_ms}")
    return {"elapsed_ms": elapsed_ms, "ms_per_call": elapsed_ms / ITERATIONS}


def experiment(torch, device, result):
    result["stage"] = "합성 Tensor 및 INT8 가중치 준비"
    generator = torch.Generator(device=device).manual_seed(SEED)
    weight = torch.randn((N, K), generator=generator, device=device, dtype=torch.bfloat16)
    inputs = torch.randn((1, K), generator=generator, device=device, dtype=torch.bfloat16)
    quantized_weight, weight_scale = quantize_rows(torch, weight)
    weight_transposed = quantized_weight.T
    padded, input_scale = prepare_input(torch, inputs)
    check_tensor(weight, (N, K), torch.bfloat16, device)
    check_tensor(inputs, (1, K), torch.bfloat16, device)
    check_tensor(quantized_weight, (N, K), torch.int8, device)
    check_tensor(weight_scale, (N, 1), torch.float32, device)
    check_tensor(padded, (PADDED_M, K), torch.int8, device)
    check_tensor(input_scale, (1, 1), torch.float32, device)
    result["tensors"] = {
        name: {**tensor_info(tensor), "stride": list(tensor.stride())}
        for name, tensor in {
            "weight_bf16": weight, "input_bf16": inputs, "weight_int8": quantized_weight,
            "weight_int8_transposed": weight_transposed, "weight_scale": weight_scale,
            "input_int8_padded": padded, "input_scale": input_scale,
        }.items()
    }

    result["stage"] = "INT32 누산 및 M=1/32 CUDA 검증"
    # |합| <= K * 127**2 < 2**31. CPU 정수 곱으로 첫 행의 정확한 참조를 구한다.
    reference_int = padded[:1].cpu().to(torch.int32) @ quantized_weight.cpu().to(torch.int32).T
    probe = result["m1_probe"] = {"status": "FAIL"}
    try:
        single = torch._int_mm(padded[:1], weight_transposed)
        torch.cuda.synchronize(device)
    except RuntimeError as error:
        probe.update({"error": str(error), "expected_m_limit": "self.size(0)" in str(error)
                      and "greater than 16" in str(error)})
        if not probe["expected_m_limit"]:
            raise
    else:
        check_tensor(single, (1, N), torch.int32, device)
        if not torch.equal(single.cpu(), reference_int):
            raise RuntimeError("M=1 INT32 출력 불일치")
        probe.update({"status": "PASS", "exact_int32_match": True})

    operations = {
        "bf16": partial(torch.nn.functional.linear, inputs, weight, None),
        "int8_matmul": partial(torch._int_mm, padded, weight_transposed),
        "int8_full": partial(int8_linear, torch, inputs, weight_transposed, weight_scale),
    }
    accumulated = operations["int8_matmul"]()
    torch.cuda.synchronize(device)
    check_tensor(accumulated, (PADDED_M, N), torch.int32, device)
    result["m32_probe"] = {
        "output": tensor_info(accumulated),
        "exact_first_row_match": torch.equal(accumulated[:1].cpu(), reference_int),
        "padded_input_rows_zero": not bool(torch.count_nonzero(padded[1:]).item()),
        "padded_output_rows_zero": not bool(torch.count_nonzero(accumulated[1:]).item()),
    }
    if not all(result["m32_probe"][key] for key in (
        "exact_first_row_match", "padded_input_rows_zero", "padded_output_rows_zero"
    )):
        raise RuntimeError("M=32 INT32 출력 또는 zero padding 검증 실패")
    result["int8_cuda_execution_success"] = True

    result["stage"] = "BF16 출력 및 수치 오차 검사"
    bf16, int8 = operations["bf16"](), operations["int8_full"]()
    torch.cuda.synchronize(device)
    check_tensor(bf16, (1, N), torch.bfloat16, device)
    check_tensor(int8, (1, N), torch.bfloat16, device)
    result["outputs"] = {"bf16": tensor_info(bf16), "int8_full": tensor_info(int8)}
    restored = (accumulated[:1].float() * input_scale * weight_scale.T).to(torch.bfloat16)
    result["full_matches_int32_restore"] = torch.equal(int8, restored)
    if not result["full_matches_int32_restore"]:
        raise RuntimeError("INT8 전체 경로의 BF16 복원 불일치")
    result["accuracy"] = error_metrics(torch, bf16, int8)
    if not result["accuracy"]["all_finite"]:
        raise RuntimeError("비유한 출력이 관측되었습니다.")

    result["stage"] = "Warm-up"
    for operation in operations.values():
        for _ in range(WARMUP):
            operation()
    torch.cuda.synchronize(device)

    result["stage"] = "perf_counter 동기화 묶음 측정"
    batches = result["timing_batches"] = []
    for index in range(ROUNDS):
        order = list(operations)
        if index % 2:
            order.reverse()
        batch = {"round": index + 1, "order": order, "measurements": {}}
        batches.append(batch)
        for key in order:
            batch["measurements"][key] = measure(torch, operations[key], device)
    medians = {
        key: median(batch["measurements"][key]["ms_per_call"] for batch in batches)
        for key in operations
    }
    result["timing_summary"] = {
        "median_ms_per_call": medians,
        "speedup_bf16_over_int8_full": medians["bf16"] / medians["int8_full"],
        "speedup_bf16_over_int8_matmul": medians["bf16"] / medians["int8_matmul"],
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=RESULT_DIR)) / "result.json"
    result = {
        "source": "이 스크립트의 신규 실행",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.orig_argv, "working_directory": str(Path.cwd()),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "status": "FAIL", "stage": "환경 확인", "int8_cuda_execution_success": False,
        "conditions": {
            "device": DEVICE, "weight_shape": [N, K], "input_shape": [1, K],
            "padded_input_shape": [PADDED_M, K], "dtype": "bfloat16", "bias": False,
            "seed": SEED, "distribution": "standard_normal", "rng_device": DEVICE,
            "quantization": "symmetric W8A8, weight per-output-channel, input per-row dynamic",
            "integer_range": [-127, 127], "scale_dtype": "float32",
            "accumulation_dtype": "int32", "output_dtype": "bfloat16",
            "warmup_per_path": WARMUP, "iterations_per_round": ITERATIONS, "rounds": ROUNDS,
            "timing": "perf_counter_ns with CUDA synchronization before and after each batch",
            "weight_quantization_timed": False, "profiler_enabled": False,
            "tunable_op_enabled": False,
        },
        "timing_paths": {
            "bf16": "M=1 BF16 Linear",
            "int8_matmul": "M=32 _int_mm only; prepared input and weight, INT32 output",
            "int8_full": "M=1 input quantization, zero padding to M=32, _int_mm, first row slice, FP32 scaling, BF16 conversion",
        },
        "limitations": [
            "동일 합성 가중치와 입력을 반복하며 실제 모델·응답 품질·Tensor Core 사용은 검증하지 않는다.",
            "묶음 평균에는 Python 호출, 출력 할당 및 CUDA 동기화 비용이 포함될 수 있다.",
            "오차 지표는 관측값이며 허용치 판정은 수행하지 않는다. 상대 L2 분모가 0이면 null이다.",
            "전력 모드, GPU 클럭 및 온도는 제어하지 않는다.",
        ],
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
        torch.cuda.set_device(device)
        result["gpu"] = torch.cuda.get_device_name(device)
        result["compute_capability"] = list(torch.cuda.get_device_capability(device))
        result["native_bf16"] = torch.cuda.is_bf16_supported(including_emulation=False)
        result["allow_bf16_reduced_precision_reduction"] = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        if not result["native_bf16"]:
            raise RuntimeError("네이티브 BF16 지원이 필요합니다.")
        with torch.inference_mode():
            experiment(torch, device, result)
        result.update({"status": "COMPLETED", "stage": "완료"})
        print(json.dumps(result["timing_summary"], indent=2), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        result.update({"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"{result['status']} | 결과: {output}", flush=True)


if __name__ == "__main__":
    main()
