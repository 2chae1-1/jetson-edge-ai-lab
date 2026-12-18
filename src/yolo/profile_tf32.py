"""YOLO26n의 단일 FP32 forward를 Nsight Compute로 프로파일링한다."""

import argparse
from datetime import datetime, timezone
import json
import os
import sys

from benchmark import verify_runtime_settings
from compare_precision import set_policy, tensor_hash, verify_model
from inference import PROJECT_ROOT, resolve_path


OUTPUT_ROOT = PROJECT_ROOT / ".cache/profiles/yolo26n"
NVTX_RANGE = "yolo26n_forward"
WARMUP = 10


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision-policy", choices=("ieee", "cudnn-conv-tf32"), default="ieee")
    parser.add_argument("--output", required=True, help="전용 결과 루트 아래의 새 실행 디렉터리")
    args = parser.parse_args(argv)
    args.device = "0"
    args.threads = 5
    args.interop_threads = 6
    args.model = resolve_path("models/yolo26n.pt")
    args.source = resolve_path(".cache/samples/bus.jpg")
    args.output = resolve_path(args.output)
    for path in (args.model, args.source):
        if not path.is_file():
            parser.error(f"로컬 파일이 없습니다: {path}")
    if OUTPUT_ROOT.resolve() != OUTPUT_ROOT or not args.output.is_relative_to(OUTPUT_ROOT) or args.output == OUTPUT_ROOT:
        parser.error(f"--output은 {OUTPUT_ROOT} 아래의 새 실행 디렉터리여야 합니다.")
    if args.output.exists() and not args.output.is_dir():
        parser.error("--output은 디렉터리여야 합니다.")
    for name in ("metadata.json", "cache"):
        target = args.output / name
        if target.exists() or target.is_symlink():
            parser.error(f"기존 실행 경로를 재사용할 수 없습니다: {target}")
    return args


def main():
    args = parse_args()
    policy = args.precision_policy
    started_at = datetime.now(timezone.utc).isoformat()
    # sudo 프로파일링의 캐시와 설정을 실행별 디렉터리에 격리한다.
    cache = args.output / "cache"
    cache.mkdir(parents=True, exist_ok=False)
    for directory in (cache / "ultralytics", cache / "tmp"):
        directory.mkdir()
    os.environ.update({
        "YOLO_CONFIG_DIR": str(cache / "ultralytics"), "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
        "XDG_CACHE_HOME": str(cache), "MPLCONFIGDIR": str(cache / "matplotlib"),
        "TORCH_HOME": str(cache / "torch"), "TMPDIR": str(cache / "tmp"), "CUDA_CACHE_DISABLE": "1",
    })
    sys.dont_write_bytecode = True
    import torch

    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.threads)
    # compare_precision과 동일하게 두 실행 모두 IEEE에서 fusion과 전처리를 준비한다.
    set_policy(torch, args, "ieee")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다.")
    device = f"cuda:{args.device}"
    import cv2
    import ultralytics

    image = cv2.imread(str(args.source))
    if image is None:
        raise RuntimeError(f"이미지를 읽을 수 없습니다: {args.source}")
    model = ultralytics.YOLO(str(args.model), task="detect")
    if model.task != "detect":
        raise RuntimeError("탐지 모델만 지원합니다.")
    model.model.float()
    observed = {}
    handles = []

    def observe_input(module, inputs):
        verify_runtime_settings(torch, args)
        observed["input"] = inputs[0].detach().clone()

    def attach_observer(predictor):
        torch.set_num_threads(args.threads)
        verify_runtime_settings(torch, args)
        handles.append(predictor.model.register_forward_pre_hook(observe_input))

    model.add_callback("on_predict_start", attach_observer)
    try:
        model.predict(
            source=image, device=args.device, imgsz=640, conf=0.25, quantize=32, batch=1,
            rect=False, augment=False, tile=False, show=False, save=False, save_txt=False, save_crop=False,
            save_frames=False, visualize=False, verbose=False, stream=False,
            project=str(args.output), name="predict", exist_ok=True,
        )
    finally:
        model.callbacks["on_predict_start"].remove(attach_observer)
        for handle in handles:
            handle.remove()
    if str(model.predictor.device) != device or "input" not in observed:
        raise RuntimeError("실제 Predictor 장치 또는 입력 관찰 검증에 실패했습니다.")
    tensor = observed["input"]
    if tensor.dtype != torch.float32 or str(tensor.device) != device or list(tensor.shape) != [1, 3, 640, 640]:
        raise RuntimeError(f"입력 FP32/장치/shape 불일치: {tensor.dtype}, {tensor.device}, {tensor.shape}")
    native = model.predictor.model.model
    baseline_model = verify_model(torch, native, device)
    input_sha256 = tensor_hash(tensor)

    requested = set_policy(torch, args, policy)
    with torch.inference_mode():
        for _ in range(WARMUP):
            native(tensor)
        actual = verify_runtime_settings(torch, args)
        if verify_model(torch, native, device) != baseline_model or tensor_hash(tensor) != input_sha256:
            raise RuntimeError("Warm-up 중 모델 상태 또는 입력 Tensor가 변경되었습니다.")
        torch.cuda.synchronize(device)
        # 모델 자체의 Detect Head를 포함하며 Predictor의 후처리는 호출하지 않는다.
        with torch.cuda.nvtx.range(NVTX_RANGE):
            result = native(tensor)
            torch.cuda.synchronize(device)
        del result
    if verify_runtime_settings(torch, args) != actual:
        raise RuntimeError("Forward 중 정밀도 정책이 변경되었습니다.")
    if verify_model(torch, native, device) != baseline_model or tensor_hash(tensor) != input_sha256:
        raise RuntimeError("Forward 중 모델 상태 또는 입력 Tensor가 변경되었습니다.")

    metadata = {
        "started_at_utc": started_at, "command": [sys.executable, *sys.argv],
        "model": str(args.model), "source": str(args.source), "device": device,
        "gpu_name": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
        "precision_policy": policy, "requested_fp32_precision": requested, "actual_fp32_precision": actual,
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "cudnn_enabled": torch.backends.cudnn.enabled, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "imgsz": 640, "batch": 1, "rect": False, "quantize": 32, "conf": 0.25,
        "input_shape": list(tensor.shape), "input_dtype": str(tensor.dtype), "input_sha256": input_sha256,
        "model_verification": baseline_model,
        "warmup_forwards": WARMUP, "profiled_forwards": 1, "nvtx_range": NVTX_RANGE,
        "initialization": "IEEE 정책의 predict 1회; 실제 FP32 입력 및 fusion 모델 확보",
    }
    with (args.output / "metadata.json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"프로파일링 Forward 및 조건 검증 완료: {args.output / 'metadata.json'}")


if __name__ == "__main__":
    main()
