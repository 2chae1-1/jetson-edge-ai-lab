"""Jetson에서 고정 조건의 로컬 Qwen3-VL 이미지 질의응답을 수행한다."""

from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns

from common import (
    MODEL_DIR, MODEL_ID, MODEL_REVISION, PROJECT_ROOT,
    configure_environment, project_path, sha256_file, verify_model_files,
)


DEVICE = "cuda:0"
MAX_IMAGE_TOKENS = 256
MAX_NEW_TOKENS = 64


def mark_time(timestamps, name, checkpoint=None):
    if checkpoint is not None:
        now = checkpoint(name)
        if timestamps is not None:
            timestamps[name] = now
        return
    if timestamps is not None:
        timestamps[name] = perf_counter_ns()


def new_result(image_path: Path, prompt: str, purpose: str) -> dict:
    return {
        "purpose": purpose,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.orig_argv,
        "working_directory": str(Path.cwd()),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_path": str(MODEL_DIR.relative_to(PROJECT_ROOT)),
        "image_path": str(image_path),
        "prompt": prompt,
        "conditions": {
            "device": DEVICE, "dtype": "bfloat16", "attention": "sdpa",
            "batch_size": 1, "max_image_tokens": MAX_IMAGE_TOKENS,
            "max_new_tokens": MAX_NEW_TOKENS, "do_sample": False,
            "num_beams": 1, "use_cache": True, "offload": False,
            "local_files_only": True,
        },
        "stage": "사전 확인",
        "status": "FAIL",
    }


def read_image(image_path, prompt, result):
    if not prompt.strip():
        raise ValueError("질문은 비어 있을 수 없습니다.")
    image_path = project_path(image_path.resolve())
    result["image_path"] = str(image_path.relative_to(PROJECT_ROOT))
    if not image_path.is_file():
        raise ValueError(f"입력 이미지 파일이 없습니다: {image_path}")

    from PIL import Image

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError(f"입력 이미지를 읽을 수 없습니다: {image_path} ({error})") from error
    result["image_size_wh"] = list(image.size)
    result["image_sha256"] = sha256_file(image_path)

    return image


def initialize_runtime(result):
    verify_model_files()
    import torch

    result["versions"] = {
        name: metadata.version(name)
        for name in ("torch", "torchvision", "transformers", "accelerate",
                     "huggingface-hub", "safetensors", "tokenizers", "Pillow")
    }
    result["cuda_build"] = torch.version.cuda
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 지원이 필요합니다.")
    device = torch.device(DEVICE)
    torch.cuda.set_device(device)
    result["native_bf16"] = torch.cuda.is_bf16_supported(including_emulation=False)
    if not result["native_bf16"]:
        raise RuntimeError("네이티브 BF16 지원이 필요합니다.")
    result["gpu"] = torch.cuda.get_device_name(device)
    torch.cuda.synchronize(device)
    return torch, device


def load_model_and_processor(torch, device, result, timestamps=None, *, checkpoint=None):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    result["stage"] = "모델 로딩"
    print("[1/3] 모델 및 프로세서 로딩", flush=True)
    if timestamps is not None:
        torch.cuda.synchronize(device)
    mark_time(timestamps, "load_start", checkpoint)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": DEVICE}, low_cpu_mem_usage=True, offload_buffers=False,
    ).eval()
    torch.cuda.synchronize(device)
    mark_time(timestamps, "model_loaded", checkpoint)
    result["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
    result["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    result["buffer_devices"] = sorted({str(b.device) for b in model.buffers()})
    result["device_map"] = {name: str(target) for name, target in model.hf_device_map.items()}
    result["attention"] = {
        "text": model.config.text_config._attn_implementation,
        "vision": model.config.vision_config._attn_implementation,
    }
    print(f"파라미터 장치={result['parameter_devices']}, dtype={result['parameter_dtypes']}", flush=True)
    if (result["parameter_devices"] != [DEVICE]
            or result["parameter_dtypes"] != ["torch.bfloat16"]
            or set(result["buffer_devices"]) - {DEVICE}
            or set(result["device_map"].values()) != {DEVICE}
            or set(result["attention"].values()) != {"sdpa"}):
        raise RuntimeError("모델의 장치, dtype 또는 attention 구현이 요청 조건과 다릅니다.")
    mark_time(timestamps, "processor_start")
    processor = AutoProcessor.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=False,
    )

    if timestamps is not None:
        torch.cuda.synchronize(device)
        mark_time(timestamps, "load_end", checkpoint)
    return model, processor


def prepare_inputs(torch, device, processor, image, prompt, result, timestamps=None,
                   *, checkpoint=None, max_image_tokens=MAX_IMAGE_TOKENS):
    result["stage"] = "전처리"
    if timestamps is None:
        print("[2/3] 단일 이미지 및 질문 전처리", flush=True)
    mark_time(timestamps, "request_start", checkpoint)
    patch_size = processor.image_processor.patch_size
    merge_size = processor.image_processor.merge_size
    pixels_per_token = (patch_size * merge_size) ** 2
    min_pixels = min(64, max_image_tokens // 2) * pixels_per_token
    max_pixels = max_image_tokens * pixels_per_token
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text], images=[image], return_tensors="pt",
        images_kwargs={"min_pixels": min_pixels, "max_pixels": max_pixels},
    )
    grid = inputs["image_grid_thw"]
    image_tokens = int((inputs["input_ids"] == processor.image_token_id).sum().item())
    result.update({
        "image_grid_thw": grid.tolist(), "image_tokens": image_tokens,
        "patch_size": patch_size, "merge_size": merge_size,
        "pixels_per_token": pixels_per_token,
        "min_pixels": min_pixels, "max_pixels": max_pixels,
        "prompt_tokens": inputs["input_ids"].shape[1],
    })
    if (inputs["input_ids"].shape[0] != 1 or grid.shape != (1, 3)
            or image_tokens != int(grid[0].prod().item()) // merge_size**2
            or not 0 < image_tokens <= max_image_tokens):
        raise RuntimeError(f"이미지 수 또는 토큰 제한 검증 실패: {image_tokens}")
    mark_time(timestamps, "preprocess_end", checkpoint)
    inputs = inputs.to(device=device, dtype=torch.bfloat16)
    result["input_tensors"] = {
        name: {"device": str(value.device), "dtype": str(value.dtype), "shape": list(value.shape)}
        for name, value in inputs.items()
    }
    if (any(value.device != device for value in inputs.values())
            or inputs["pixel_values"].dtype != torch.bfloat16):
        raise RuntimeError("CUDA 입력 Tensor 배치 검증 실패")
    torch.cuda.synchronize(device)
    mark_time(timestamps, "transfer_end", checkpoint)
    if timestamps is None:
        print(f"이미지 토큰={image_tokens}, 전체 입력 토큰={result['prompt_tokens']}", flush=True)

    return inputs


def generate_response(torch, device, model, processor, inputs, result, timestamps=None, streamer=None,
                      *, checkpoint=None, max_new_tokens=MAX_NEW_TOKENS):
    result["stage"] = "생성"
    if timestamps is None:
        print("[3/3] Greedy decoding", flush=True)
    eos_token_ids = model.generation_config.eos_token_id
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    result["eos_token_ids"] = eos_token_ids
    generation_options = {"streamer": streamer} if streamer is not None else {}
    with torch.inference_mode():
        mark_time(timestamps, "generate_start", checkpoint)
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_ids,
            do_sample=False, num_beams=1, use_cache=True,
            temperature=1.0, top_p=1.0, top_k=50,
            return_dict_in_generate=False, **generation_options,
        )
        mark_time(timestamps, "generate_return")
    torch.cuda.synchronize(device)
    mark_time(timestamps, "generate_end", checkpoint)
    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
    result["generated_tokens"] = new_tokens.shape[1]
    result["output_device"] = str(generated.device)
    token_ids = new_tokens[0].tolist()
    result["generated_token_ids"] = token_ids
    result["last_token_id"] = token_ids[-1] if token_ids else None
    eos_reached = result["last_token_id"] in (eos_token_ids or [])
    token_limit_reached = len(token_ids) == max_new_tokens
    result["eos_reached"] = eos_reached
    result["token_limit_reached"] = token_limit_reached
    result["finish_reason"] = {
        (True, False): "eos",
        (False, True): "max_new_tokens",
        (True, True): "eos_at_token_limit",
        (False, False): "unknown",
    }[eos_reached, token_limit_reached]
    result["response"] = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    if (generated.device != device or not 0 < result["generated_tokens"] <= max_new_tokens
            or not result["response"]):
        raise RuntimeError("생성 장치, 토큰 수 또는 응답 검증 실패")
    mark_time(timestamps, "response_end", checkpoint)


def run_request(torch, device, model, processor, image, prompt, result, timestamps=None, streamer=None,
                *, checkpoint=None, max_image_tokens=MAX_IMAGE_TOKENS, max_new_tokens=MAX_NEW_TOKENS):
    inputs = prepare_inputs(torch, device, processor, image, prompt, result, timestamps, checkpoint=checkpoint,
                            max_image_tokens=max_image_tokens)
    generate_response(torch, device, model, processor, inputs, result, timestamps, streamer, checkpoint=checkpoint,
                      max_new_tokens=max_new_tokens)


def run_inference(image_path: Path, prompt: str, *, result_dir: Path, purpose: str) -> None:
    configure_environment(offline=True)
    project_path(result_dir).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=result_dir))
    result = new_result(image_path, prompt, purpose)
    peak_tracking = False
    try:
        image = read_image(image_path, prompt, result)
        torch, device = initialize_runtime(result)
        torch.cuda.reset_peak_memory_stats(device)
        peak_tracking = True
        model, processor = load_model_and_processor(torch, device, result)
        run_request(torch, device, model, processor, image, prompt, result)
        result["status"] = "PASS"
        print(f"생성 토큰={result['generated_tokens']}, 종료 조건={result['finish_reason']}\n"
              f"응답={result['response']}", flush=True)
    except Exception as error:
        result["error_type"] = type(error).__name__
        result["error"] = str(error)
        raise
    finally:
        if peak_tracking:
            result["cuda_max_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            result["cuda_max_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            print(f"CUDA 최대 allocated={result['cuda_max_allocated_bytes']:,} bytes, "
                  f"reserved={result['cuda_max_reserved_bytes']:,} bytes", flush=True)
        result_path = output / "result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{result['status']} | 결과: {result_path}", flush=True)
