"""Lab 06-D: Qwen3-VL의 단일 INT4 Linear 교체 통합 검증."""

import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import weakref

from benchmark import PhaseObserver, record_error
from common import IMAGE_PATH, PROJECT_ROOT, configure_environment, project_path
from inference import (
    generate_response, initialize_runtime, load_model_and_processor, new_result,
    prepare_inputs, read_image,
)
from int4_linear_check import (
    GROUP_SIZE, INNER_K_TILES, K, N, SEED, WEIGHT_KEY, check_tensor, quantize, tensor_info,
)
from smoke_test import PROMPT


TARGET = WEIGHT_KEY.removesuffix(".weight")
RESULT_DIR = PROJECT_ROOT / "results/vlm/int4_vlm_smoke_test"
IMAGE_SHA256 = "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"


@contextmanager
def memory_stage(torch, device, report):
    """단계별 독립 peak를 기록하고 기존 예외를 보존한다."""
    observer = PhaseObserver(torch, device)
    report["status"] = "FAIL"
    failed = False
    try:
        report["cuda_before"] = observer.begin("start")
        yield observer
    except (Exception, KeyboardInterrupt) as error:
        failed = True
        record_error(report, error)
        raise
    finally:
        try:
            report["cuda_after"] = observer.finish("failed" if failed else "end")
            if report["cuda_after"]["max_allocated_bytes"] is None:
                raise RuntimeError("단계별 CUDA peak 검증 실패")
            if not failed:
                report["status"] = "PASS"
        except (Exception, KeyboardInterrupt) as error:
            report["cuda_memory_error"] = str(error)
            if not failed:
                raise
        finally:
            report["boundaries"] = observer.boundaries
            report["segments"] = observer.segments
            report["memory_errors"] = observer.errors


def replace_target(torch, device, model, report):
    original = model.get_submodule(TARGET)
    if (type(original) is not torch.nn.Linear or original.bias is not None
            or (original.out_features, original.in_features) != (N, K)):
        raise RuntimeError("대상 Linear의 규격 불일치")
    check_tensor(original.weight, (N, K), torch.bfloat16, device)
    report["original_weight"] = tensor_info(original.weight)
    original_ref = weakref.ref(original)
    weight_ref = weakref.ref(original.weight)

    # ID만 기록해 교체 전 모듈 및 Tensor를 참조하지 않는다.
    modules_before = {name: id(module) for name, module in model.named_modules()}
    parameters_before = {name: id(value) for name, value in model.named_parameters()}
    buffers_before = {name: id(value) for name, value in model.named_buffers()}

    class Int4Linear(torch.nn.Module):
        def __init__(self, packed, params):
            super().__init__()
            self.in_features = K
            self.out_features = N
            self.register_buffer("packed_weight", packed)
            self.register_buffer("scale_and_zero", params)

        def forward(self, inputs):
            if (inputs.ndim < 1 or inputs.shape[-1] != K
                    or inputs.dtype != torch.bfloat16 or inputs.device != self.packed_weight.device):
                raise RuntimeError("INT4 Linear 입력 규격 불일치")
            flat = inputs.reshape(-1, K).contiguous()
            output = torch._weight_int4pack_mm(
                flat, self.packed_weight, GROUP_SIZE, self.scale_and_zero,
            )
            check_tensor(output, (flat.shape[0], N), torch.bfloat16, flat.device)
            return output.reshape(*inputs.shape[:-1], N)

    with torch.inference_mode():
        byte_weights, params, restored = quantize(torch, original.weight)
        del restored
        check_tensor(byte_weights, (N, K // 2), torch.uint8, device)
        check_tensor(params, (K // GROUP_SIZE, N, 2), torch.bfloat16, device)
        packed = torch._convert_weight_to_int4pack(byte_weights, INNER_K_TILES)
        check_tensor(packed, (N // 8, K // (INNER_K_TILES * 16), 32, INNER_K_TILES // 2),
                     torch.int32, device)
        del byte_weights
        replacement = Int4Linear(packed, params).eval()
        torch.cuda.synchronize(device)
    report["packed_weight"] = tensor_info(packed)
    report["scale_and_zero"] = tensor_info(params)
    model.set_submodule(TARGET, replacement, strict=True)
    del original

    modules_after = {name: id(module) for name, module in model.named_modules()}
    changed = sorted(name for name in modules_before.keys() | modules_after.keys()
                     if modules_before.get(name) != modules_after.get(name))
    report.update({"module_names": changed, "module_count": len(changed),
                   "original_module_released": original_ref() is None,
                   "original_weight_released": weight_ref() is None})
    del parameters_before[WEIGHT_KEY]
    buffers_before.update({f"{TARGET}.packed_weight": id(packed), f"{TARGET}.scale_and_zero": id(params)})
    report["other_parameters_unchanged"] = parameters_before == {
        name: id(value) for name, value in model.named_parameters()
    }
    report["buffers_verified"] = buffers_before == {name: id(value) for name, value in model.named_buffers()}
    if (changed != [TARGET] or not report["other_parameters_unchanged"] or not report["buffers_verified"]
            or not report["original_module_released"] or not report["original_weight_released"]):
        raise RuntimeError("단일 모듈 교체 또는 원본 가중치 해제 검증 실패")


def generate_checked(torch, device, model, processor, inputs, run, prompt_tokens):
    calls = run["linear_calls"] = []
    logits_checks = run["logits_checks"] = []
    run["status"] = "FAIL"
    run["phase_calls"] = {"prefill": 0, "decode": 0}
    torch.manual_seed(SEED)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    with memory_stage(torch, device, run.setdefault("memory", {})) as memory:
        def linear_pre_hook(module, args):
            value = args[0]
            shape = list(value.shape)
            phase = "prefill" if not calls else "decode"
            calls.append({"phase": phase, "input_shape": shape, "input_dtype": str(value.dtype),
                          "input_device": str(value.device), "completed": False})
            length = prompt_tokens if phase == "prefill" else 1
            if shape != [1, length, K] or value.dtype != torch.bfloat16 or value.device != device:
                raise RuntimeError(f"{phase} Linear 입력 규격 불일치: {shape}")

        def linear_hook(module, args, output):
            call = calls[-1]
            shape = [*call["input_shape"][:-1], N]
            call.update({"output_shape": list(output.shape), "output_dtype": str(output.dtype),
                         "output_device": str(output.device),
                         "all_finite": bool(torch.isfinite(output).all().item())})
            check_tensor(output, tuple(shape), torch.bfloat16, device)
            if not call["all_finite"]:
                raise RuntimeError("Linear 출력에 비유한값 발견")
            call["completed"] = True
            run["phase_calls"][call["phase"]] += 1

        def logits_hook(module, args, output):
            logits = output.logits
            finite = bool(torch.isfinite(logits).all().item())
            logits_checks.append({"shape": list(logits.shape), "device": str(logits.device),
                                  "all_finite": finite})
            if not finite or logits.device != device:
                raise RuntimeError("모델 logits의 유한값 또는 장치 검증 실패")
            if len(logits_checks) == 1:
                memory.checkpoint("prefill_forward_end")

        try:
            with ExitStack() as stack:
                target = model.get_submodule(TARGET)
                stack.callback(target.register_forward_pre_hook(linear_pre_hook).remove)
                stack.callback(target.register_forward_hook(linear_hook).remove)
                stack.callback(model.register_forward_hook(logits_hook).remove)
                generate_response(torch, device, model, processor, inputs, run)
        finally:
            # 요청별 cache와 hook을 해제한다. 기록에는 형태와 스칼라만 남긴다.
            model.model.rope_deltas = None
            run["rng_state_changed"] = {
                "cpu": not torch.equal(cpu_rng, torch.get_rng_state()),
                "cuda": not torch.equal(cuda_rng, torch.cuda.get_rng_state(device)),
            }
        count = run["generated_tokens"]
        run["all_finite"] = (bool(calls) and all(call.get("all_finite", False) for call in calls)
                             and bool(logits_checks) and all(check["all_finite"] for check in logits_checks))
        if (len(calls) != count or len(logits_checks) != count or not run["all_finite"]
                or run["phase_calls"] != {"prefill": 1, "decode": count - 1}
                or run["finish_reason"] == "unknown"):
            raise RuntimeError("생성 토큰 수와 Linear/logits 호출 또는 종료 조건 검증 실패")
    run["status"] = "PASS" if run["phase_calls"]["decode"] else "INCOMPLETE"


def compare_tokens(original, int4):
    first = next((index for index, (a, b) in enumerate(zip(original, int4)) if a != b), None)
    if first is None and len(original) != len(int4):
        first = min(len(original), len(int4))
    return {
        "exact_match": first is None,
        "first_mismatch_index_0based": first,
        "original_token_id": original[first] if first is not None and first < len(original) else None,
        "int4_token_id": int4[first] if first is not None and first < len(int4) else None,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    configure_environment(offline=True)
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=RESULT_DIR)) / "result.json"
    result = new_result(IMAGE_PATH, PROMPT, "Lab 06-D 단일 INT4 Linear 통합 smoke test")
    result["conditions"].update({"target_module": TARGET, "group_size": GROUP_SIZE,
                                 "inner_k_tiles": INNER_K_TILES, "seed": SEED,
                                 "model_loads_requested": 1, "requests_per_variant": 1})
    result["limitations"] = [
        "단일 이미지·질문의 토큰 일치 여부로 모델 품질을 판정하지 않는다.",
        "유한값 검사는 대상 Linear 출력과 각 forward의 모델 logits에 한정한다.",
        "메모리 경계는 generation 시작부터 첫 모델 forward 종료까지와 이후 요청 종료까지이다.",
        "유한값 검사 및 CUDA 동기화가 포함된 smoke test 시간은 성능 비교에 사용하지 않는다.",
    ]
    memory = result["memory"] = {}
    replacement = result["replacement"] = {"module_names": [], "module_count": 0}
    result["int4_cuda_execution_success"] = False
    try:
        if Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv-vlm").resolve():
            raise RuntimeError("프로젝트의 .venv-vlm Python이 필요합니다.")
        image = read_image(IMAGE_PATH, PROMPT, result)
        if result["image_sha256"] != IMAGE_SHA256:
            raise RuntimeError("Lab 05-E bus 이미지 SHA-256 불일치")
        torch, device = initialize_runtime(result)
        if torch.__version__ != "2.8.0" or result["versions"]["transformers"] != "4.57.6":
            raise RuntimeError("Lab 05-E/06-C의 PyTorch 2.8.0 및 Transformers 4.57.6이 필요합니다.")
        with memory_stage(torch, device, memory.setdefault("loading", {})):
            model, processor = load_model_and_processor(torch, device, result)
        if any(module.training for module in model.modules()):
            raise RuntimeError("전체 모델의 eval 상태 확인 실패")
        result["generation_config_do_sample"] = model.generation_config.do_sample
        result["generation_randomness"] = "generate의 do_sample=False, num_beams=1로 Greedy 선택, eval 및 동일 Torch seed 적용"
        with memory_stage(torch, device, memory.setdefault("inputs", {})):
            inputs = prepare_inputs(torch, device, processor, image, PROMPT, result)
            if result["prompt_tokens"] <= 1:
                raise RuntimeError("여러 토큰 Prefill 입력이 필요합니다.")
        result["stage"] = "원본 BF16 생성"
        original = result["original"] = {"replaced_modules": [], "replacement_count": 0}
        generate_checked(torch, device, model, processor, inputs, original, result["prompt_tokens"])
        result["stage"] = "단일 INT4 모듈 교체"
        with memory_stage(torch, device, memory.setdefault("replacement", {})):
            replace_target(torch, device, model, replacement)
        result["stage"] = "INT4 통합 생성"
        int4 = result["int4"] = {"replaced_modules": replacement["module_names"],
                                  "replacement_count": replacement["module_count"]}
        generate_checked(torch, device, model, processor, inputs, int4, result["prompt_tokens"])
        result["int4_cuda_execution_success"] = int4["phase_calls"] == {
            "prefill": 1, "decode": int4["generated_tokens"] - 1,
        } and int4["status"] == "PASS"
        result["token_comparison"] = compare_tokens(original["generated_token_ids"], int4["generated_token_ids"])
        with memory_stage(torch, device, memory.setdefault("cleanup", {})):
            del inputs
            del model, processor
        result["stage"] = "완료"
        result["status"] = "PASS" if original["status"] == int4["status"] == "PASS" else "INCOMPLETE"
    except (Exception, KeyboardInterrupt) as error:
        record_error(result, error)
        raise
    finally:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"{result['status']} | 결과: {output}", flush=True)


if __name__ == "__main__":
    main()
