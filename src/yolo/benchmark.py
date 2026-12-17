"""메모리에 로딩한 단일 이미지로 로컬 YOLO FP32 반복 추론을 측정한다."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import time

from inference import PROJECT_ROOT, resolve_path


METRICS = ("preprocess_ms", "inference_ms", "postprocess_ms", "stages_total_ms", "wall_clock_ms")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="로컬 YOLO 단일 이미지의 CPU/GPU FP32 반복 추론 벤치마크",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="models/yolo26n.pt", help="로컬 .pt 모델")
    parser.add_argument("--source", default=".cache/samples/bus.jpg", help="로컬 입력 이미지")
    parser.add_argument("--device", default="0", help="CUDA GPU 번호 또는 cpu")
    parser.add_argument("--imgsz", type=int, default=640, help="입력 크기 설정값")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence 임계값")
    parser.add_argument("--warmup", type=int, default=10, help="최초 predict 이후 추가 준비 횟수")
    parser.add_argument("--iterations", type=int, default=100, help="통계에 포함할 반복 횟수")
    parser.add_argument("--output", help="프로젝트 내부 출력 디렉터리; 기본값은 장치별 경로")
    args = parser.parse_args(argv)
    if args.imgsz <= 0 or args.iterations <= 0 or args.warmup < 0:
        parser.error("--imgsz와 --iterations는 양수, --warmup은 0 이상의 정수여야 합니다.")
    if not 0 <= args.conf <= 1:
        parser.error("--conf는 0 이상 1 이하이어야 합니다.")
    args.device = args.device.lower()
    if args.device != "cpu" and not (args.device.isascii() and args.device.isdecimal()):
        parser.error("--device는 CUDA GPU 번호(예: 0) 또는 cpu여야 합니다.")
    if args.output is None:
        suffix = "cpu" if args.device == "cpu" else "gpu"
        args.output = f".cache/benchmarks/yolo26n_{suffix}"
    for name in ("model", "source", "output"):
        setattr(args, name, resolve_path(getattr(args, name)))
    for path in (args.model, args.source):
        if not path.is_file():
            parser.error(f"로컬 파일이 없습니다: {path}. 자동 다운로드하지 않습니다.")
    if args.model.suffix.lower() != ".pt":
        parser.error("--model은 기존 로컬 .pt 모델이어야 합니다.")
    if not args.output.is_relative_to(PROJECT_ROOT):
        parser.error("--output은 프로젝트 내부 경로여야 합니다.")
    if args.output.exists() and not args.output.is_dir():
        parser.error("--output은 디렉터리 경로여야 합니다.")
    for name in ("measurements.csv", "summary.json"):
        target = args.output / name
        if target.is_symlink() or target in (args.model, args.source):
            parser.error(f"입력 파일 또는 심볼릭 링크를 출력으로 덮어쓸 수 없습니다: {target}")
        if target.exists() and not target.is_file():
            parser.error(f"출력 파일 경로가 일반 파일이 아닙니다: {target}")
        if target.exists() and any(os.path.samefile(target, p) for p in (args.model, args.source)):
            parser.error(f"입력 파일의 하드 링크를 덮어쓸 수 없습니다: {target}")
    return args


def latency_statistics(values):
    """모집단 표준편차와 선형 보간 P95를 밀리초 단위로 계산한다."""
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("지연 시간은 유한한 0 이상 값의 비어 있지 않은 목록이어야 합니다.")
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower = math.floor(position)
    upper = math.ceil(position)
    mean = statistics.mean(values)
    return {
        "mean": mean,
        "median": statistics.median(values),
        "std": statistics.pstdev(values),
        "p95": ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower),
        "min": ordered[0],
        "max": ordered[-1],
        "fps_from_mean": 1000 / mean if mean > 0 else None,
    }


def timed_predict(model, image, settings, torch, device):
    """GPU만 측정 경계에서 동기화하며 결과 접근은 측정 뒤에 수행한다."""
    if device != "cpu":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    results = model.predict(source=image, **settings)
    if device != "cpu":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000
    if len(results) != 1:
        raise RuntimeError("단일 이미지 결과만 지원합니다.")
    return results[0], elapsed_ms


def main():
    # 도움말과 인자 검사는 외부 패키지 import 및 CUDA 초기화보다 먼저 수행한다.
    args = parse_args()
    cache_dir = PROJECT_ROOT / ".cache"
    config_dir = cache_dir / "ultralytics"
    temp_dir = cache_dir / "tmp"
    config_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "YOLO_CONFIG_DIR": str(config_dir), "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
        "XDG_CACHE_HOME": str(cache_dir), "MPLCONFIGDIR": str(cache_dir / "matplotlib"),
        "TORCH_HOME": str(cache_dir / "torch"), "TMPDIR": str(temp_dir), "CUDA_CACHE_DISABLE": "1",
    })
    sys.dont_write_bytecode = True

    import cv2
    import torch
    import ultralytics

    started_at = datetime.now(timezone.utc).isoformat()
    image = cv2.imread(str(args.source))
    if image is None:
        raise SystemExit(f"오류: 이미지를 읽을 수 없습니다: {args.source}")
    expected_device = "cpu" if args.device == "cpu" else f"cuda:{int(args.device)}"
    # 모델 생성은 CPU 체크포인트 로드 구간이며 float 변환은 별도 측정한다.
    start = time.perf_counter()
    model = ultralytics.YOLO(str(args.model), task="detect")
    model_creation_ms = (time.perf_counter() - start) * 1000
    if model.task != "detect":
        raise SystemExit("오류: 객체 탐지 모델만 지원합니다.")
    start = time.perf_counter()
    model.model.float()
    fp32_conversion_ms = (time.perf_counter() - start) * 1000
    settings = dict(
        device=args.device, imgsz=args.imgsz, conf=args.conf, quantize=32, batch=1,
        rect=False, show=False, save=False, save_txt=False, save_crop=False,
        save_frames=False, visualize=False, verbose=False, stream=False,
        project=str(args.output.parent), name=args.output.name, exist_ok=True,
    )

    # 공개 콜백과 PyTorch pre-hook으로 최초 실제 forward 입력만 관찰한다.
    # hook은 즉시 제거하여 반복 측정에 관찰 비용을 넣지 않는다.
    tensor_input = {"shape": None, "dtype": None, "device": None}
    handles = []

    def observe_input(module, inputs):
        tensor = inputs[0]
        tensor_input.update(shape=list(tensor.shape), dtype=str(tensor.dtype), device=str(tensor.device))
        handles[0].remove()

    def attach_observer(predictor):
        handles.append(predictor.model.register_forward_pre_hook(observe_input))

    model.add_callback("on_predict_start", attach_observer)
    try:
        first_result, first_predict_ms = timed_predict(model, image, settings, torch, expected_device)
    finally:
        model.callbacks["on_predict_start"].remove(attach_observer)
        for handle in handles:
            handle.remove()
    actual_device = str(model.predictor.device)
    if actual_device != expected_device:
        raise SystemExit(f"오류: 요청 장치={expected_device}, 실제 장치={actual_device}. 결과를 저장하지 않습니다.")
    if tensor_input["device"] != expected_device or tensor_input["dtype"] != "torch.float32":
        raise SystemExit(f"오류: 실제 입력 Tensor 장치 또는 FP32 검증 실패: {tensor_input}")
    del first_result

    for _ in range(args.warmup):
        timed_predict(model, image, settings, torch, actual_device)
    measurements = []
    for iteration in range(1, args.iterations + 1):
        result, wall_ms = timed_predict(model, image, settings, torch, actual_device)
        row = {"iteration": iteration}
        for stage in ("preprocess", "inference", "postprocess"):
            row[f"{stage}_ms"] = float(result.speed[stage])
        row["stages_total_ms"] = sum(row[f"{s}_ms"] for s in ("preprocess", "inference", "postprocess"))
        row["wall_clock_ms"] = wall_ms
        row["detections"] = len(result.boxes) if result.boxes is not None else 0
        measurements.append(row)
    stats = {metric: latency_statistics([r[metric] for r in measurements]) for metric in METRICS}
    packages = {}
    for name in ("torch", "torchvision", "numpy", "ultralytics-opencv-headless", "opencv-python-headless"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report = {
        "started_at_utc": started_at,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "packages": packages, "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "opencv": cv2.__version__, "torch_cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(actual_device) if actual_device != "cpu" else None,
            "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "power_mode_clocks_temperature": "미측정",
        },
        "settings": {
            "model": str(args.model), "source": str(args.source), "output": str(args.output),
            "device_requested": args.device, "device": actual_device, "precision": "FP32", "quantize": 32,
            "imgsz": args.imgsz, "rect": False, "conf": args.conf, "batch": 1,
            "warmup": args.warmup, "iterations": args.iterations,
            "original_image_shape_hwc": list(image.shape), "tensor_input": tensor_input,
            "tensor_observation": "최초 predict의 AutoBackend forward pre-hook; 반복 전 제거",
        },
        "startup_ms": {"model_creation": model_creation_ms, "fp32_conversion": fp32_conversion_ms,
                       "first_predict": first_predict_ms},
        "statistics_ms": stats,
        "definitions": {
            "std": "모집단 표준편차: sqrt(sum((x-mean)^2)/N)",
            "p95": "정렬 후 위치 (N-1)*0.95의 양옆 값을 선형 보간 (0 기반)",
            "fps_from_mean": "1000/평균 지연 시간(ms); 실제 영상 스트리밍 FPS 아님",
        },
        "timing_scope": {
            "wall_clock": "메모리 이미지 predict 전체 호출 + GPU 종료 동기화; 시작 전 GPU 동기화는 제외",
            "stages": "Results.speed의 이미지당 전처리/추론/후처리 시간 및 합계",
            "excluded": "이미지 파일 읽기·디코딩, 모델 생성·FP32 변환, 최초 호출, 추가 warmup, 결과 접근·통계·저장",
            "first_predict": "Predictor 초기화·장치 준비·내부 warmup 및 최초 입력 관찰 비용이 포함될 수 있음",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "measurements.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["iteration", *METRICS, "detections"])
        writer.writeheader()
        writer.writerows(measurements)
    (args.output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"실제 장치: {actual_device}, 입력 Tensor: {tensor_input}, 반복: {args.iterations}")
    print(f"평균 predict Wall-clock: {stats['wall_clock_ms']['mean']:.3f} ms")
    print(f"측정 CSV 및 요약 JSON 저장: {args.output} (동일 파일명 덮어쓰기)")


if __name__ == "__main__":
    main()
