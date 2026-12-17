"""기존 로컬 모델로 단일 이미지의 FP32 객체 탐지를 수행한다."""

import argparse
import json
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value: str) -> Path:
    """상대 경로는 현재 작업 위치가 아닌 프로젝트 루트를 기준으로 해석한다."""
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="기존 YOLO 모델로 단일 이미지의 FP32 객체 탐지를 수행합니다.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="models/yolo26n.pt", help="로컬 PyTorch 모델 경로")
    parser.add_argument("--source", default=".cache/samples/bus.jpg", help="입력 이미지 경로")
    parser.add_argument("--device", default="0", help="CUDA GPU 번호 또는 cpu")
    parser.add_argument("--imgsz", type=int, default=640, help="입력 크기 설정값")
    parser.add_argument("--conf", type=float, default=0.25, help="탐지 Confidence 임계값")
    parser.add_argument(
        "--output", default=".cache/runs/yolo26n_python", help="프로젝트 내부 출력 디렉터리"
    )
    args = parser.parse_args()
    if args.imgsz <= 0:
        parser.error("--imgsz는 양의 정수여야 합니다.")
    if not 0 <= args.conf <= 1:
        parser.error("--conf는 0 이상 1 이하이어야 합니다.")
    args.device = args.device.lower()
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device는 CUDA GPU 번호(예: 0) 또는 cpu여야 합니다.")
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
    for name in ("annotated.jpg", "detections.json"):
        target = args.output / name
        if target.is_symlink() or target in (args.model, args.source):
            parser.error(f"입력 파일 또는 심볼릭 링크를 출력으로 덮어쓸 수 없습니다: {target}")
    return args


def main() -> None:
    # --help와 인자 오류는 외부 라이브러리 로드 및 GPU 초기화 전에 처리한다.
    args = parse_args()
    cache_dir = PROJECT_ROOT / ".cache"
    config_dir = cache_dir / "ultralytics"
    temp_dir = cache_dir / "tmp"
    config_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["XDG_CACHE_HOME"] = str(cache_dir)
    os.environ["MPLCONFIGDIR"] = str(cache_dir / "matplotlib")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TMPDIR"] = str(temp_dir)
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    sys.dont_write_bytecode = True

    import cv2
    from ultralytics import YOLO

    # 배열을 전달하여 디렉터리·동영상·URL 대신 단일 이미지로 입력을 제한한다.
    image = cv2.imread(str(args.source))
    if image is None:
        raise SystemExit(f"오류: 이미지를 읽을 수 없습니다: {args.source}")
    model = YOLO(str(args.model), task="detect")
    if model.task != "detect":
        raise SystemExit("오류: 객체 탐지 모델만 지원합니다.")
    model.model.float()
    result = model.predict(
        source=image,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        quantize=32,
        batch=1,
        rect=True,
        show=False,
        save=False,
        verbose=False,
        project=str(args.output.parent),
        name=args.output.name,
        exist_ok=True,
    )[0]
    # 이 버전은 추론용 모델을 복제하므로 원본 model.device를 사용하지 않는다.
    actual_device = str(model.predictor.device)
    expected_device = "cpu" if args.device == "cpu" else f"cuda:{int(args.device)}"
    if actual_device != expected_device:
        raise SystemExit(
            f"오류: 요청 장치={args.device} ({expected_device}), 실제 추론 장치={actual_device}. "
            "장치가 일치하지 않아 결과를 저장하지 않습니다."
        )
    result = result.cpu()

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": float(box.conf.item()),
                "bbox_xyxy": box.xyxy[0].tolist(),
            })

    speed = {key: float(result.speed[key]) for key in ("preprocess", "inference", "postprocess")}
    report = {
        "model": str(args.model),
        "source": str(args.source),
        "device_requested": args.device,
        "device": actual_device,
        "precision": "FP32",
        "imgsz": args.imgsz,
        "confidence_threshold": args.conf,
        "original_image_size": {"width": image.shape[1], "height": image.shape[0]},
        "bbox_format": "xyxy",
        "bbox_coordinate_system": "original_image_pixels",
        "speed_ms": speed,
        "timing_scope": "Results.speed의 단일 이미지 단계별 시간이며 End-to-End 지연 시간이 아님",
        "detections": detections,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    image_path = args.output / "annotated.jpg"
    json_path = args.output / "detections.json"
    if not cv2.imwrite(str(image_path), result.plot(show=False, save=False)):
        raise SystemExit(f"오류: 결과 이미지를 저장할 수 없습니다: {image_path}")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"실행 장치: {actual_device}, FP32, 탐지 객체 수: {len(detections)}")
    for detection in detections:
        print(
            f"클래스 ID={detection['class_id']}, 이름={detection['class_name']}, "
            f"Confidence={detection['confidence']:.6f}, "
            f"xyxy={detection['bbox_xyxy']}"
        )
    print(
        f"전처리={speed['preprocess']:.3f} ms, 추론={speed['inference']:.3f} ms, "
        f"후처리={speed['postprocess']:.3f} ms"
    )
    print("위 시간은 단일 이미지의 단계별 측정값이며 End-to-End 지연 시간이 아닙니다.")
    print(f"결과 이미지: {image_path}\n탐지 JSON: {json_path}")


if __name__ == "__main__":
    main()
