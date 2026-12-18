"""Lab 06-B/06-C의 합성 또는 실제 가중치를 이용한 단일 INT4 CUDA Linear 검증."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile

from common import (
    MODEL_DIR, MODEL_FILES, MODEL_ID, MODEL_REVISION, PROJECT_ROOT,
    configure_environment, project_path,
)


DEVICE = "cuda:0"
N, K = 2048, 6144
GROUP_SIZE = 128
INNER_K_TILES = 2
SEED = 42
WARMUP = 10
ITERATIONS = 100
ROUNDS = 3
RESULT_DIR = PROJECT_ROOT / "results/vlm/int4_linear_check"
REAL_RESULT_DIR = PROJECT_ROOT / "results/vlm/int4_linear_real_weight_check"
WEIGHT_KEY = "model.language_model.layers.0.mlp.down_proj.weight"

# PyTorch 2.8.0의 로컬 _meta_registrations.py 및 공식 테스트·CUDA 구현.
REFERENCES = [
    "https://github.com/pytorch/pytorch/blob/v2.8.0/test/test_linalg.py#L6725",
    "https://github.com/pytorch/pytorch/blob/v2.8.0/torch/testing/_internal/common_quantization.py#L502",
    "https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/int4mm.cu",
]


def tensor_info(tensor):
    return {
        "shape": list(tensor.shape), "dtype": str(tensor.dtype),
        "device": str(tensor.device), "contiguous": tensor.is_contiguous(),
        "storage_bytes": tensor.untyped_storage().nbytes(),
    }


def check_tensor(tensor, shape, dtype, device):
    if (tuple(tensor.shape) != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()):
        raise RuntimeError(f"Tensor 규격 불일치: {tensor_info(tensor)}")


def checkpoint_header(stream):
    """safetensors 헤더에서 대상 Tensor와 파일 내 데이터 범위를 확인한다."""
    file_bytes = os.fstat(stream.fileno()).st_size
    if file_bytes != MODEL_FILES["model.safetensors"]:
        raise RuntimeError("고정 리비전의 체크포인트 파일 크기 불일치")
    header_bytes = int.from_bytes(stream.read(8), "little")
    if not 0 < header_bytes <= min(100_000_000, file_bytes - 8):
        raise RuntimeError("safetensors 헤더 길이 불일치")
    header = json.loads(stream.read(header_bytes))
    entry = header[WEIGHT_KEY]
    if entry["shape"] != [N, K] or entry["dtype"] != "BF16":
        raise RuntimeError(f"체크포인트 Tensor 규격 불일치: {entry}")
    start, end = entry["data_offsets"]
    data_start = 8 + header_bytes
    if not (0 <= start < end <= file_bytes - data_start and end - start == N * K * 2):
        raise RuntimeError(f"체크포인트 Tensor 데이터 범위 불일치: {entry}")
    return {
        "tensor_key": WEIGHT_KEY, **entry, "file_bytes": file_bytes,
        "header_bytes": header_bytes, "tensor_bytes": end - start,
        "file_offset": data_start + start,
    }


def load_checkpoint_weight(torch, device, result):
    path = project_path(MODEL_DIR / "model.safetensors")
    with path.open("rb", buffering=0) as stream:
        metadata = checkpoint_header(stream)
        result["checkpoint"].update(metadata)
        result["stage"] = "대상 BF16 Tensor 읽기"
        # 헤더에서 확인한 단일 Tensor의 바이트 범위만 CPU 버퍼에 읽는다.
        stream.seek(metadata["file_offset"])
        data = bytearray(metadata["tensor_bytes"])
        if stream.readinto(data) != len(data):
            raise RuntimeError("체크포인트 Tensor 데이터 읽기 실패")
    if sys.byteorder != "little":
        raise RuntimeError("little-endian BF16 환경이 필요합니다.")
    weight = torch.frombuffer(data, dtype=torch.bfloat16).reshape(N, K)
    return weight.to(device)


def quantize(torch, weight):
    """그룹별 affine INT4 양자화와 실제 BF16 양자화 파라미터 기반 복원."""
    groups = weight.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    lower = groups.amin(dim=-1, keepdim=True)
    upper = groups.amax(dim=-1, keepdim=True)
    scale = (upper - lower).clamp_min(1e-6) / 15
    zero = lower + 8 * scale
    codes = ((groups - lower) / scale).round().clamp(0, 15).to(torch.uint8)

    # CUDA 규격: 짝수 K는 상위 nibble, 홀수 K는 하위 nibble.
    codes_2d = codes.reshape(N, K)
    byte_weights = ((codes_2d[:, ::2] << 4) | codes_2d[:, 1::2]).contiguous()
    # [K/group, N, 2]에서 scale과 실수 zero offset을 함께 저장한다.
    params = torch.stack((scale.squeeze(-1), zero.squeeze(-1)), dim=-1)
    params = params.transpose(0, 1).to(torch.bfloat16).contiguous()

    # 커널은 (code - 8) * scale + zero를 BF16 FMA로 복원한다.
    # 실제로 전달할 BF16 파라미터를 FP32로 계산한 뒤 BF16으로 반올림한다.
    stored_scale, stored_zero = params.transpose(0, 1).float().unbind(dim=-1)
    restored = torch.addcmul(
        stored_zero.unsqueeze(-1), codes.float() - 8, stored_scale.unsqueeze(-1)
    ).reshape(N, K).to(torch.bfloat16)
    return byte_weights, params, restored


def error_metrics(torch, reference, actual):
    reference, actual = reference.double(), actual.double()
    finite = bool(torch.isfinite(reference).all().item() and torch.isfinite(actual).all().item())
    metrics = {"all_finite": finite, "mae": None, "rmse": None,
               "max_abs_error": None, "relative_l2_error": None,
               "reference_l2_norm": None}
    if finite:
        difference = actual - reference
        norm = torch.linalg.vector_norm(reference).item()
        error_norm = torch.linalg.vector_norm(difference).item()
        metrics.update({
            "mae": difference.abs().mean().item(),
            "rmse": difference.square().mean().sqrt().item(),
            "max_abs_error": difference.abs().max().item(),
            "reference_l2_norm": norm,
            "relative_l2_error": error_norm / norm if norm else None,
        })
    return metrics


def measure(torch, operation, device):
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERATIONS):
        operation()
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end) / ITERATIONS
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"유효하지 않은 CUDA Event 시간: {elapsed}")
    return elapsed


def experiment(torch, device, result):
    result["stage"] = "합성 Tensor 생성"
    if N % 8 or K % (INNER_K_TILES * 16) or K % GROUP_SIZE:
        raise ValueError("INT4 패킹 정렬 조건 불충족")
    generator = torch.Generator(device=device).manual_seed(SEED)
    weight = torch.randn((N, K), generator=generator, device=device, dtype=torch.bfloat16)
    inputs = torch.randn((1, K), generator=generator, device=device, dtype=torch.bfloat16)
    if "checkpoint" in result:
        # 06-B와 동일한 CUDA RNG 순서로 입력을 생성한 뒤 실제 가중치를 읽는다.
        del weight
        result["stage"] = "체크포인트 헤더 확인"
        weight = load_checkpoint_weight(torch, device, result)
    check_tensor(weight, (N, K), torch.bfloat16, device)
    check_tensor(inputs, (1, K), torch.bfloat16, device)
    result["tensors"] = {"weight_bf16": tensor_info(weight), "input": tensor_info(inputs)}

    result["stage"] = "INT4 양자화 및 명시적 복원"
    byte_weights, params, restored = quantize(torch, weight)
    check_tensor(byte_weights, (N, K // 2), torch.uint8, device)
    check_tensor(params, (K // GROUP_SIZE, N, 2), torch.bfloat16, device)
    check_tensor(restored, (N, K), torch.bfloat16, device)
    torch.cuda.synchronize(device)
    result["tensors"].update({
        "weight_uint8_before_pack": tensor_info(byte_weights),
        "scale_and_zero": tensor_info(params),
        "weight_restored_bf16": tensor_info(restored),
    })
    result["scale_bytes"] = result["zero_bytes"] = params.numel() // 2 * params.element_size()

    result["stage"] = "INT4 CUDA 패킹"
    packed = torch._convert_weight_to_int4pack(byte_weights, INNER_K_TILES)
    torch.cuda.synchronize(device)
    check_tensor(packed, (N // 8, K // (INNER_K_TILES * 16), 32, INNER_K_TILES // 2),
                 torch.int32, device)
    result["tensors"]["weight_int4_packed"] = tensor_info(packed)
    result["packed_with_params_bytes"] = (
        packed.untyped_storage().nbytes() + params.untyped_storage().nbytes()
    )
    del byte_weights

    operations = {
        "A": partial(torch.nn.functional.linear, inputs, weight, None),
        "C": partial(torch._weight_int4pack_mm, inputs, packed, GROUP_SIZE, params),
    }
    result["stage"] = "A/B BF16 Linear"
    a = operations["A"]()
    b = torch.nn.functional.linear(inputs, restored, None)
    torch.cuda.synchronize(device)
    result["stage"] = "C INT4 CUDA Linear"
    c = operations["C"]()
    torch.cuda.synchronize(device)
    check_tensor(c, (1, N), torch.bfloat16, device)
    result["int4_cuda_execution_success"] = True

    result["stage"] = "정확성 검사"
    result["outputs"] = {}
    for name, output in zip(("A", "B", "C"), (a, b, c)):
        check_tensor(output, (1, N), torch.bfloat16, device)
        result["outputs"][name] = {
            **tensor_info(output), "all_finite": bool(torch.isfinite(output).all().item()),
        }
    result["accuracy"] = {
        "A_C_quantization_and_kernel": error_metrics(torch, a, c),
        "B_C_conversion_and_kernel": error_metrics(torch, b, c),
    }
    if not all(output["all_finite"] for output in result["outputs"].values()):
        raise RuntimeError("비유한 출력이 관측되었습니다.")

    result["stage"] = "Warm-up"
    for operation in operations.values():
        for _ in range(WARMUP):
            operation()
    torch.cuda.synchronize(device)

    result["stage"] = "CUDA Event 측정"
    batches = result["timing_batches"] = []
    for index in range(ROUNDS):
        order = ("A", "C") if index % 2 == 0 else ("C", "A")
        times = {key: measure(torch, operations[key], device) for key in order}
        batches.append({"round": index + 1, "order": order, "ms_per_call": times,
                        "speedup_A_over_C": times["A"] / times["C"]})
    averages = {key: mean(batch["ms_per_call"][key] for batch in batches) for key in operations}
    result["timing_summary"] = {"mean_ms_per_call": averages,
                                 "speedup_A_over_C": averages["A"] / averages["C"]}


def load_synthetic_comparison(path, conditions):
    path = project_path(path).resolve()
    if not path.is_relative_to(RESULT_DIR.resolve()):
        raise RuntimeError("06-B 결과 경로가 필요합니다.")
    with path.open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    if (baseline["status"] != "COMPLETED" or not baseline["int4_cuda_execution_success"]
            or baseline["conditions"] != conditions or "checkpoint" in baseline):
        raise RuntimeError("완료된 동일 조건의 06-B 결과가 필요합니다.")
    fields = (
        "started_at_utc", "command", "conditions", "torch_version", "torch_git_version",
        "cuda_build", "gpu", "compute_capability", "native_bf16",
        "allow_bf16_reduced_precision_reduction", "tensors", "scale_bytes", "zero_bytes",
        "packed_with_params_bytes", "outputs", "accuracy", "timing_batches", "timing_summary",
    )
    return {"result_path": str(path), **{key: baseline[key] for key in fields}}


def compare_with_synthetic(result):
    baseline = result["synthetic_comparison"]
    error_deltas = {}
    for name, metrics in result["accuracy"].items():
        current = metrics["relative_l2_error"]
        previous = baseline["accuracy"][name]["relative_l2_error"]
        error_deltas[name] = (
            current - previous if current is not None and previous is not None else None
        )
    result["comparison_delta_real_minus_synthetic"] = {
        "relative_l2_error": error_deltas,
        "packed_with_params_bytes": result["packed_with_params_bytes"] - baseline["packed_with_params_bytes"],
        "mean_ms_per_call": {
            key: value - baseline["timing_summary"]["mean_ms_per_call"][key]
            for key, value in result["timing_summary"]["mean_ms_per_call"].items()
        },
        "speedup_A_over_C": (
            result["timing_summary"]["speedup_A_over_C"] - baseline["timing_summary"]["speedup_A_over_C"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-weight", action="store_true", help="06-C 실제 가중치 검증")
    parser.add_argument("--synthetic-result", type=Path, help="비교할 06-B result.json 경로")
    args = parser.parse_args()
    if args.real_weight != (args.synthetic_result is not None):
        parser.error("--real-weight와 --synthetic-result는 함께 지정해야 합니다.")
    result_dir = REAL_RESULT_DIR if args.real_weight else RESULT_DIR
    project_path(result_dir).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=result_dir)) / "result.json"
    result = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.orig_argv, "working_directory": str(Path.cwd()),
        "status": "FAIL", "stage": "환경 확인", "int4_cuda_execution_success": False,
        "conditions": {
            "device": DEVICE, "weight_shape": [N, K], "input_shape": [1, K],
            "dtype": "bfloat16", "bias": False, "seed": SEED, "distribution": "standard_normal",
            "group_size": GROUP_SIZE, "inner_k_tiles": INNER_K_TILES,
            "quantization_calculation_dtype": "float32", "scale_and_zero_dtype": "bfloat16",
            "warmup_per_path": WARMUP, "iterations_per_round": ITERATIONS, "rounds": ROUNDS,
            "timing": "CUDA Event", "profiler_enabled": False, "tunable_op_enabled": False,
        },
        "references": REFERENCES,
        "limitations": [
            "오차 지표는 관측값이며 수치 허용치 판정은 수행하지 않는다. 상대 L2 분모가 0이면 null이다.",
            ("반복되는 동일 실제 가중치와 합성 입력은 캐시·클럭 효과의 영향을 받는다."
             if args.real_weight else "반복되는 동일 합성 가중치와 입력은 캐시·클럭 효과의 영향을 받는다."),
            "CUDA Event 묶음 시간에는 반복 호출 사이 GPU 유휴 시간이 반영될 수 있다.",
            "단일 Linear 결과를 전체 VLM Decode 성능으로 일반화할 수 없다.",
            "Scale/Zero 바이트는 한 interleaved Tensor의 각 성분 크기이며 CUDA peak에는 비교용 Tensor와 임시 버퍼가 포함된다.",
            "공식 CUDA 구현은 INT4 가중치를 BF16으로 복원한다. 실제 Jetson의 Tensor Core 명령 사용은 미검증이다.",
        ],
    }
    if args.real_weight:
        result["checkpoint"] = {
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "path": str(MODEL_DIR / "model.safetensors"), "tensor_key": WEIGHT_KEY,
            "load_method": "read-only header and single tensor byte range",
        }
        result["input_generation"] = {
            "device": DEVICE, "seed": SEED, "dtype": "bfloat16", "shape": [1, K],
            "distribution": "standard_normal", "rng_order": [[N, K], [1, K]],
        }
        result["limitations"].append(
            "실제 가중치에 합성 입력을 사용하므로 모델 응답 품질을 검증하지 않는다. "
            "06-B와의 비교는 별도 실행의 캐시·클럭·온도 영향을 받는다."
        )
        result["limitations"].append(
            "06-B의 입력 생성 순서를 재현하기 위해 임시 합성 가중치를 생성 후 해제하며, "
            "CUDA peak에는 이 과정과 실제 가중치 전송의 영향이 포함된다."
        )
    peak_tracking = False
    try:
        if args.real_weight:
            result["stage"] = "06-B 비교 결과 확인"
            result["synthetic_comparison"] = load_synthetic_comparison(
                args.synthetic_result, result["conditions"]
            )
            result["stage"] = "환경 확인"
        if Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv-vlm").resolve():
            raise RuntimeError("프로젝트의 .venv-vlm Python이 필요합니다.")
        configure_environment(offline=True)
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"
        import torch

        result.update({"torch_version": torch.__version__, "cuda_build": torch.version.cuda,
                       "torch_git_version": torch.version.git_version})
        if torch.__version__ != "2.8.0" or not torch.cuda.is_available():
            raise RuntimeError("PyTorch 2.8.0 및 CUDA 지원이 필요합니다.")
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
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        peak_tracking = True
        with torch.inference_mode():
            experiment(torch, device, result)
        if args.real_weight:
            result["stage"] = "06-B 결과 비교"
            compare_with_synthetic(result)
        result["stage"] = "완료"
        result["status"] = "COMPLETED"
    except (Exception, KeyboardInterrupt) as error:
        result["error_type"] = type(error).__name__
        result["error"] = str(error)
        raise
    finally:
        if peak_tracking:
            try:
                result["cuda_peak"] = {
                    "allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "reserved_bytes": torch.cuda.max_memory_reserved(device),
                }
            except Exception as error:
                result["cuda_peak_error"] = str(error)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"{result['status']} | 결과: {output}", flush=True)


if __name__ == "__main__":
    main()
