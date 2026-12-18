"""Jetson에서 고정 조건의 로컬 Qwen3-VL 기능 검증을 수행한다."""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile

from common import (
    IMAGE_PATH, MODEL_DIR, MODEL_ID, MODEL_REVISION, PROJECT_ROOT, RESULT_DIR,
    configure_environment, project_path, sha256_file, verify_model_files,
)


DEVICE = "cuda:0"
MAX_IMAGE_TOKENS = 256
MAX_NEW_TOKENS = 64
PROMPT = "이 이미지에 어떤 내용이 보이는지 한국어로 간단히 설명해 주세요."


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    configure_environment(offline=True)
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=RESULT_DIR))
    result = {
        "purpose": "기능 검증",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.orig_argv,
        "working_directory": str(Path.cwd()),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_path": str(MODEL_DIR.relative_to(PROJECT_ROOT)),
        "image_path": str(IMAGE_PATH.relative_to(PROJECT_ROOT)),
        "prompt": PROMPT,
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
    peak_tracking = False
    try:
        verify_model_files()
        if not project_path(IMAGE_PATH).is_file():
            raise RuntimeError(f"기존 입력 이미지가 없습니다: {IMAGE_PATH}")

        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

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
        torch.cuda.reset_peak_memory_stats(device)
        peak_tracking = True

        result["stage"] = "모델 로딩"
        print("[1/3] 모델 및 프로세서 로딩", flush=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_DIR, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": DEVICE}, low_cpu_mem_usage=True, offload_buffers=False,
        ).eval()
        torch.cuda.synchronize(device)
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
        processor = AutoProcessor.from_pretrained(
            MODEL_DIR, local_files_only=True, trust_remote_code=False,
        )

        result["stage"] = "전처리"
        print("[2/3] 단일 이미지 및 질문 전처리", flush=True)
        with Image.open(IMAGE_PATH) as source:
            image = source.convert("RGB")
        result["image_size_wh"] = list(image.size)
        result["image_sha256"] = sha256_file(IMAGE_PATH)
        patch_size = processor.image_processor.patch_size
        merge_size = processor.image_processor.merge_size
        pixels_per_token = (patch_size * merge_size) ** 2
        min_pixels = 64 * pixels_per_token
        max_pixels = MAX_IMAGE_TOKENS * pixels_per_token
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": PROMPT},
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
            "min_pixels": min_pixels, "max_pixels": max_pixels,
            "prompt_tokens": inputs["input_ids"].shape[1],
        })
        if (inputs["input_ids"].shape[0] != 1 or grid.shape != (1, 3)
                or image_tokens != int(grid[0].prod().item()) // merge_size**2
                or not 0 < image_tokens <= MAX_IMAGE_TOKENS):
            raise RuntimeError(f"이미지 수 또는 토큰 제한 검증 실패: {image_tokens}")
        inputs = inputs.to(device=device, dtype=torch.bfloat16)
        result["input_tensors"] = {
            name: {"device": str(value.device), "dtype": str(value.dtype), "shape": list(value.shape)}
            for name, value in inputs.items()
        }
        if (any(value.device != device for value in inputs.values())
                or inputs["pixel_values"].dtype != torch.bfloat16):
            raise RuntimeError("CUDA 입력 Tensor 배치 검증 실패")
        torch.cuda.synchronize(device)
        print(f"이미지 토큰={image_tokens}, 전체 입력 토큰={result['prompt_tokens']}", flush=True)

        result["stage"] = "생성"
        print("[3/3] Greedy decoding", flush=True)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False, num_beams=1, use_cache=True,
                temperature=1.0, top_p=1.0, top_k=50,
                return_dict_in_generate=False,
            )
        torch.cuda.synchronize(device)
        new_tokens = generated[:, inputs["input_ids"].shape[1]:]
        result["generated_tokens"] = new_tokens.shape[1]
        result["output_device"] = str(generated.device)
        result["response"] = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        if (generated.device != device or not 0 < result["generated_tokens"] <= MAX_NEW_TOKENS
                or not result["response"]):
            raise RuntimeError("생성 장치, 토큰 수 또는 응답 검증 실패")
        result["status"] = "PASS"
        print(f"생성 토큰={result['generated_tokens']}\n응답={result['response']}", flush=True)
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


if __name__ == "__main__":
    main()
