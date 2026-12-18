"""동일 YOLO26n 입력의 IEEE/Convolution TF32 허용 정책별 Raw 출력과 최종 탐지를 비교한다.

실행: .venv/bin/python -B src/yolo/compare_precision.py
기존 benchmark의 첫 predict로 전처리·fusion을 준비하고 동일 모델을 재사용한다.
Detect.forward 반환값 [1]의 Raw dict와 동일 forward의 Predictor 후처리 결과를 비교한다.
Tensor별 지표와 구조를 JSON에 남기며 전체 집계는 모든 Tensor 원소를 가중한다.
feats 등 중복 표현도 집계에 포함되므로 탐지 정확도 지표로 해석하지 않는다.
TF32 허용 Getter는 커널 사용의 증거가 아니다. 커널 프로파일링은 수행하지 않는다.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import sys

from benchmark import precision_backends, verify_runtime_settings
from inference import PROJECT_ROOT, resolve_path


OUTPUT_ROOT = PROJECT_ROOT / ".cache/benchmarks/yolo26n_precision_comparison"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", default="0", help="로컬 CUDA GPU 번호")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--interop-threads", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=10, help="정책별 추가 Warm-up 횟수")
    parser.add_argument("--output", help="전용 결과 루트의 하위 디렉터리; 기본값은 새 시각별 디렉터리")
    args = parser.parse_args(argv)
    if not (args.device.isascii() and args.device.isdecimal()):
        parser.error("--device는 CUDA GPU 번호여야 합니다. CPU 대체 실행은 지원하지 않습니다.")
    if args.threads <= 0 or args.interop_threads <= 0 or args.warmup < 0:
        parser.error("스레드 수는 양수, --warmup은 0 이상이어야 합니다.")
    args.model = resolve_path("models/yolo26n.pt")
    args.source = resolve_path(".cache/samples/bus.jpg")
    default_output = OUTPUT_ROOT / datetime.now(timezone.utc).strftime("detections_%Y%m%d_%H%M%S_%f")
    args.output = resolve_path(args.output or str(default_output))
    for path in (args.model, args.source):
        if not path.is_file():
            parser.error(f"로컬 파일이 없습니다: {path}. 다운로드하지 않습니다.")
    # 루트 자체가 외부나 기존 벤치마크로 연결된 경우도 거부한다.
    if OUTPUT_ROOT.is_symlink() or OUTPUT_ROOT.resolve() != OUTPUT_ROOT:
        parser.error("전용 결과 루트의 심볼릭 링크 경로는 허용하지 않습니다.")
    if not args.output.is_relative_to(OUTPUT_ROOT):
        parser.error(f"--output은 {OUTPUT_ROOT} 내부여야 합니다.")
    if args.output.exists() and not args.output.is_dir():
        parser.error("--output은 디렉터리여야 합니다.")
    target = args.output / "comparison.json"
    if target.exists() or target.is_symlink():
        parser.error(f"기존 결과를 덮어쓰지 않습니다: {target}. 새 하위 --output을 지정하세요.")
    return args


def set_policy(torch, args, policy):
    args.precision_policy = policy
    requested = {}
    for name, backend in precision_backends(torch).items():
        requested[name] = "tf32" if name == "cudnn.conv" and policy == "cudnn-conv-tf32" else "ieee"
        backend.fp32_precision = requested[name]
    verify_runtime_settings(torch, args)
    return requested


def tensor_hash(tensor):
    """dtype·shape는 별도 기록하고 Tensor의 실제 비트를 해시한다."""
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def verify_model(torch, model, device):
    parameters = list(model.named_parameters())
    if not parameters or any(module.training for module in model.modules()):
        raise RuntimeError("파라미터가 있는 eval 모델이 필요합니다.")
    state_hash = hashlib.sha256()
    for name, tensor in [*parameters, *model.named_buffers()]:
        if str(tensor.device) != device:
            raise RuntimeError(f"모델 Tensor가 요청 CUDA 장치에 없습니다: {name}, {tensor.device}")
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise RuntimeError(f"모델 Tensor가 FP32가 아닙니다: {name}, {tensor.dtype}")
        state_hash.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        state_hash.update(tensor_hash(tensor).encode())
    return {"parameter_tensors": len(parameters), "floating_parameters_fp32": True,
            "parameters_and_buffers_device": device, "eval": True,
            "parameters_and_buffers_sha256": state_hash.hexdigest()}


def snapshot(torch, value, device):
    """컨테이너 구조를 유지하며 GPU 출력을 CPU에 복사한다. 미지원 타입은 중단한다."""
    if isinstance(value, torch.Tensor):
        if str(value.device) != device or value.dtype != torch.float32:
            raise RuntimeError(f"Raw 출력은 CUDA FP32여야 합니다: {value.device}, {value.dtype}")
        if not torch.isfinite(value).all().item():
            raise RuntimeError("Raw 출력에 NaN 또는 Inf가 있습니다.")
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Raw dict는 문자열 키만 지원합니다.")
        return {key: snapshot(torch, item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(snapshot(torch, item, device) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"지원하지 않는 Raw 출력 타입: {type(value).__name__}")


def metrics_from_sums(count, maximum, absolute, squared, dot, norm_a, norm_b, equal):
    denominator = math.sqrt(norm_a) * math.sqrt(norm_b)
    return {
        "numel": count, "maximum_absolute_error": maximum if count else None,
        "mean_absolute_error": absolute / count if count else None,
        "rmse": math.sqrt(squared / count) if count else None,
        "cosine_similarity": max(-1.0, min(1.0, dot / denominator)) if denominator else None,
        "exact_equality": equal,
    }


def compare_outputs(torch, reference, candidate):
    """Tensor 경로를 정렬·결합하지 않고 동일 위치끼리 FP64 CPU로 비교한다."""
    totals = dict(count=0, maximum=0.0, absolute=0.0, squared=0.0,
                  dot=0.0, norm_a=0.0, norm_b=0.0, equal=True)

    def visit(left, right):
        if type(left) is not type(right):
            raise TypeError("두 출력의 컨테이너/Tensor 타입이 다릅니다.")
        if isinstance(left, torch.Tensor):
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ValueError("두 출력 Tensor의 shape/dtype이 다릅니다.")
            a, b = left.double().reshape(-1), right.double().reshape(-1)
            if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
                raise ValueError("출력 오차 계산에는 유한한 값만 허용합니다.")
            delta = a - b
            sums = dict(count=a.numel(), maximum=delta.abs().max().item() if a.numel() else 0.0,
                        absolute=delta.abs().sum().item(), squared=delta.square().sum().item(),
                        dot=(a * b).sum().item(), norm_a=a.square().sum().item(),
                        norm_b=b.square().sum().item(), equal=torch.equal(left, right))
            for key, value in sums.items():
                if key == "maximum":
                    totals[key] = max(totals[key], value)
                elif key == "equal":
                    totals[key] = totals[key] and value
                else:
                    totals[key] += value
            return {"type": "Tensor", "shape": list(left.shape), "dtype": str(left.dtype),
                    "metrics": metrics_from_sums(**sums)}
        if isinstance(left, dict):
            if list(left) != list(right):
                raise ValueError("두 출력 dict의 키 또는 순서가 다릅니다.")
            return {"type": "dict", "items": {key: visit(left[key], right[key]) for key in left}}
        if isinstance(left, (list, tuple)):
            if len(left) != len(right):
                raise ValueError("두 출력 시퀀스의 길이가 다릅니다.")
            return {"type": type(left).__name__, "items": [visit(a, b) for a, b in zip(left, right)]}
        if left != right:
            raise ValueError("두 출력의 비 Tensor 메타데이터가 다릅니다.")
        return {"type": type(left).__name__, "value": left}

    tree = visit(reference, candidate)
    if totals["count"] == 0:
        raise ValueError("비교할 Raw 출력 Tensor가 없습니다.")
    return {"tree": tree, "aggregate": metrics_from_sums(**totals)}


def compare_detections(reference, candidate, names, box_iou):
    """원본 이미지 좌표의 CPU Detection Tensor를 클래스별 IoU로 일대일 대응한다."""
    iou_threshold = 0.5

    def describe(boxes):
        detections = []
        for index, (x1, y1, x2, y2, conf, cls) in enumerate(boxes.tolist()):
            detections.append({
                "index": index, "class_id": int(cls), "class_name": names[int(cls)],
                "xyxy_px": [x1, y1, x2, y2], "confidence": conf,
            })
        return {
            "count": len(detections),
            "class_counts": dict(sorted(Counter(d["class_id"] for d in detections).items())),
            "detections": detections,
        }

    ieee, tf32 = describe(reference), describe(candidate)
    left, right = ieee["detections"], tf32["detections"]
    pairs = []
    if left and right:
        ious = box_iou(reference[:, :4], candidate[:, :4]).tolist()
        for i, row in enumerate(ious):
            for j, iou in enumerate(row):
                if left[i]["class_id"] == right[j]["class_id"] and iou >= iou_threshold:
                    pairs.append((-iou, i, j))

    matched_left, matched_right = set(), set()
    matches = []
    for negative_iou, i, j in sorted(pairs):
        if i in matched_left or j in matched_right:
            continue
        matched_left.add(i)
        matched_right.add(j)
        matches.append({
            "ieee_index": i, "cudnn_conv_tf32_index": j, "class_id": left[i]["class_id"],
            "iou": -negative_iou,
            "box_absolute_difference_xyxy_px": [
                abs(a - b) for a, b in zip(left[i]["xyxy_px"], right[j]["xyxy_px"])
            ],
            "confidence_absolute_difference": abs(left[i]["confidence"] - right[j]["confidence"]),
        })
    return {
        "matching_method": "동일 클래스의 IoU 내림차순 greedy 일대일 대응; 동률은 IEEE, TF32 인덱스 오름차순",
        "matching_iou_threshold_inclusive": iou_threshold,
        "box_iou_implementation": "ultralytics.utils.metrics.box_iou (CPU)",
        "coordinate_format": "원본 이미지의 xyxy 픽셀 좌표",
        "ieee": ieee, "cudnn-conv-tf32": tf32,
        "matched_count": len(matches), "matches": matches,
        "unmatched_ieee": [d for d in left if d["index"] not in matched_left],
        "unmatched_cudnn_conv_tf32": [d for d in right if d["index"] not in matched_right],
    }


def main():
    args = parse_args()
    cache = PROJECT_ROOT / ".cache"
    for directory in (cache / "ultralytics", cache / "tmp"):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "YOLO_CONFIG_DIR": str(cache / "ultralytics"), "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
        "XDG_CACHE_HOME": str(cache), "MPLCONFIGDIR": str(cache / "matplotlib"),
        "TORCH_HOME": str(cache / "torch"), "TMPDIR": str(cache / "tmp"), "CUDA_CACHE_DISABLE": "1",
    })
    sys.dont_write_bytecode = True
    import torch

    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.threads)
    set_policy(torch, args, "ieee")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. CPU로 대체하지 않습니다.")
    device = f"cuda:{int(args.device)}"
    import cv2
    import ultralytics
    from ultralytics.utils.metrics import box_iou

    started_at = datetime.now(timezone.utc).isoformat()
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
        # 내부 warmup이 여러 번 호출해도 마지막 실제 이미지 입력을 보존한다.
        observed["input"] = inputs[0].detach().clone()

    def attach_observer(predictor):
        torch.set_num_threads(args.threads)  # 기존 benchmark와 동일한 select_device 이후 복원
        verify_runtime_settings(torch, args)
        handles.append(predictor.model.register_forward_pre_hook(observe_input))

    model.add_callback("on_predict_start", attach_observer)
    try:
        model.predict(
            source=image, device=args.device, imgsz=640, conf=0.25, quantize=32, batch=1,
            rect=False, augment=False, tile=False, show=False, save=False, save_txt=False, save_crop=False,
            save_frames=False, visualize=False, verbose=False, stream=False,
            project=str(args.output.parent), name=args.output.name, exist_ok=True,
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
    predictor = model.predictor
    native = predictor.model.model
    baseline_model = verify_model(torch, native, device)
    input_sha256 = tensor_hash(tensor)
    postprocess_settings = {name: getattr(predictor.args, name) for name in (
        "conf", "iou", "classes", "agnostic_nms", "max_det", "nms", "tile", "augment",
    )}
    postprocess_settings.update({
        "predictor": type(predictor).__name__,
        "native_end2end": bool(native.end2end),
        "backend_end2end": bool(predictor.model.end2end),
        "head_max_det": native.model[-1].max_det,
        "head_agnostic_nms": native.model[-1].agnostic_nms,
    })
    outputs, detections, policies = {}, {}, {}
    with torch.inference_mode():
        for policy in ("ieee", "cudnn-conv-tf32"):
            requested = set_policy(torch, args, policy)
            actual_input = tensor.clone()
            input_equal = torch.equal(actual_input, tensor) and tensor_hash(actual_input) == input_sha256
            if not input_equal:
                raise RuntimeError("두 정책 입력의 비트 단위 동일성 검증에 실패했습니다.")

            def check_forward(module, inputs):
                verify_runtime_settings(torch, args)
                if inputs[0] is not actual_input or inputs[0].dtype != torch.float32 or str(inputs[0].device) != device:
                    raise RuntimeError("실제 forward 입력 FP32/장치/객체가 다릅니다.")

            handle = native.register_forward_pre_hook(check_forward)
            try:
                # 최초 호출 1회 + benchmark와 동일한 추가 warmup 후 수집한다.
                for _ in range(1 + args.warmup):
                    native(actual_input)
                torch.cuda.synchronize(device)
                result = native(actual_input)
                torch.cuda.synchronize(device)
            finally:
                handle.remove()
            if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[1], dict):
                raise RuntimeError("예상한 Detect.forward의 (decoded, raw_dict) 구조가 아닙니다.")
            outputs[policy] = snapshot(torch, result[1], device)
            decoded = result[0]
            if not isinstance(decoded, torch.Tensor) or decoded.ndim != 3 or decoded.shape[0] != 1:
                raise RuntimeError("예상한 단일 이미지 Detection 출력 구조가 아닙니다.")
            # 초기 predict의 Predictor와 원본 배치를 재사용하여 실제 후처리를 적용한다.
            # 설치된 nms.non_max_suppression은 BxNx6 또는 end2end 출력이면 필터링만 수행한다.
            bypass_nms = decoded.shape[-1] == 6 or predictor.model.end2end
            final_results = predictor.finalize_results(
                predictor.postprocess(result, actual_input, predictor.batch[1])
            )
            if len(final_results) != 1 or final_results[0].boxes is None:
                raise RuntimeError("단일 이미지의 최종 Detection Results가 필요합니다.")
            boxes = final_results[0].boxes.data
            if boxes.ndim != 2 or boxes.shape[1] != 6 or not torch.isfinite(boxes).all().item():
                raise RuntimeError("최종 Detection은 유한한 (N, 6) xyxy/conf/class Tensor여야 합니다.")
            detections[policy] = boxes.detach().cpu().clone()
            state = verify_model(torch, native, device)
            if state != baseline_model or tensor_hash(actual_input) != input_sha256:
                raise RuntimeError("실험 중 모델 상태 또는 입력 Tensor가 변경되었습니다.")
            policies[policy] = {
                "requested_fp32_precision": requested,
                "actual_fp32_precision_after_collection": verify_runtime_settings(torch, args),
                "input_exact_equality": input_equal, "input_sha256": tensor_hash(actual_input),
                "input_shape": list(actual_input.shape), "input_dtype": str(actual_input.dtype),
                "input_device": str(actual_input.device), "model_verification": state,
                "warmup_forwards": 1 + args.warmup, "collected_forwards": 1,
                "raw_output_all_tensors_cuda_fp32_finite": True,
                "decoded_output_shape": list(decoded.shape),
                "postprocess_nms_bypassed": bool(bypass_nms),
            }
            del result

    report = {
        "started_at_utc": started_at, "command": [sys.executable, *sys.argv],
        "environment": {
            "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
            "torch_cuda": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
            "gpu_name": torch.cuda.get_device_name(device),
            "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
            "cudnn_enabled": torch.backends.cudnn.enabled, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "power_mode_clocks_temperature": "미측정",
        },
        "settings": {
            "model": str(args.model), "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "source": str(args.source), "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
            "output": str(args.output), "device": device, "imgsz": 640, "rect": False,
            "batch": 1, "quantize": 32, "conf": 0.25, "warmup": args.warmup,
            "threads_requested": args.threads, "interop_threads_requested": args.interop_threads,
            "original_image_shape_hwc": list(image.shape), "policy_order": list(policies),
            "initialization": "IEEE 정책의 benchmark 동일 predict 1회; 동일 fusion 모델과 입력 재사용",
            "output_selector": "native DetectionModel.forward(input)[1]; Detect Raw dict; NMS/Top-k 이전",
            "detection_postprocess": postprocess_settings,
        },
        "policies": policies, "comparison": compare_outputs(torch, outputs["ieee"], outputs["cudnn-conv-tf32"]),
        "detection_comparison": compare_detections(
            detections["ieee"], detections["cudnn-conv-tf32"], predictor.model.names, box_iou
        ),
        "definitions": {
            "reference": "GPU IEEE FP32", "candidate": "GPU FP32 + cuDNN Convolution TF32 허용 정책",
            "maximum_absolute_error": "max(abs(candidate-reference))",
            "mean_absolute_error": "sum(abs(candidate-reference))/N",
            "rmse": "sqrt(sum((candidate-reference)^2)/N)",
            "cosine_similarity": "dot(reference,candidate)/(norm(reference)*norm(candidate)); 영벡터는 null",
            "exact_equality": "동일 shape/dtype Tensor의 torch.equal; 비트 단위 동등성과는 구분",
            "aggregate": "모든 Tensor 원소를 FP64 CPU로 집계; feats 등 중복 표현 포함; 빈 Tensor 지표는 null",
        },
        "limitations": {
            "tf32_kernel_usage_verified": False,
            "tf32_kernel_usage": "미확인; Getter는 허용 정책만 입증하며 실제 커널 사용을 입증하지 않음",
            "repeatability": "정책별 출력 1회; 동일 정책 반복 오차 및 실행 순서 영향은 미측정",
            "interpretation": "단일 이미지의 Raw 출력 및 최종 Detection 차이; mAP 또는 데이터셋 정확도 평가가 아님",
        },
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "comparison.json").open("x", encoding="utf-8") as file:
        file.write(serialized)
    print(json.dumps(report["comparison"]["aggregate"], ensure_ascii=False, indent=2))
    print(f"비교 JSON 저장: {args.output / 'comparison.json'} (TF32 커널 사용 여부 미확인)")


if __name__ == "__main__":
    main()
