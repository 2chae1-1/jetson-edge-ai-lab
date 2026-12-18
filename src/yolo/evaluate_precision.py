"""COCO val2017에서 IEEE와 cuDNN Convolution TF32 허용 정책을 별도 프로세스로 비교한다."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from compare_precision import set_policy, verify_model
from benchmark import verify_runtime_settings
from inference import PROJECT_ROOT, resolve_path


OUTPUT_ROOT = PROJECT_ROOT / ".cache/benchmarks/yolo26n_coco_precision"
POLICIES = ("ieee", "cudnn-conv-tf32")
COCO_COUNT = 5000
ULTRALYTICS_VERSION = "8.4.244"
METRIC_NAMES = ("precision", "recall", "mAP50", "mAP50-95")
SETTINGS = dict(batch=1, imgsz=640, half=False, quantize=32, conf=0.001, iou=0.7,
                max_det=300, rect=False, augment=False, tile=False, nms=True,
                agnostic_nms=False, single_cls=False, classes=None, channels_last=False,
                fraction=1.0, workers=0, cache=False, compile=False, plots=False,
                amp=False, deterministic=False, seed=0,
                save_json=True, save_txt=False, save=False, mode="val", task="detect", split="val")


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", default="data/coco", help="로컬 COCO 루트 (val2017/과 annotations/)")
    parser.add_argument("--model", default="models/yolo26n.pt", help="로컬 COCO 80클래스 .pt 가중치")
    parser.add_argument("--limit", type=int, default=COCO_COUNT, help="고정 표본 이미지 수 (1~5000)")
    parser.add_argument("--seed", type=int, default=0, help="표본 선택 seed")
    parser.add_argument("--list-images", action="store_true", help="Annotation으로 선택한 파일명만 출력하고 종료")
    parser.add_argument("--reference", action="store_true", help="설치된 공식 pycocotools로 COCO AP도 계산")
    parser.add_argument("--device", default="0", help="로컬 CUDA GPU 번호")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--interop-threads", type=int, default=6)
    parser.add_argument("--output", help="전용 결과 루트 하위의 새 디렉터리")
    parser.add_argument("--worker", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.limit <= COCO_COUNT or min(args.threads, args.interop_threads) <= 0:
        parser.error("이미지 수는 1~5000, 스레드 수는 양수여야 합니다.")
    if not (args.device.isascii() and args.device.isdecimal()):
        parser.error("--device는 CUDA GPU 번호여야 합니다.")
    args.data, args.model = resolve_path(args.data), resolve_path(args.model)
    if any(not p.is_relative_to(PROJECT_ROOT) for p in (args.data, args.model)):
        parser.error("데이터와 모델은 프로젝트 내부에 있어야 합니다.")
    if args.worker and not args.output:
        parser.error("내부 worker에는 --output이 필요합니다.")
    default = OUTPUT_ROOT / datetime.now(timezone.utc).strftime("val_%Y%m%d_%H%M%S_%f")
    args.output = resolve_path(args.output or str(default))
    if OUTPUT_ROOT.resolve() != OUTPUT_ROOT or args.output == OUTPUT_ROOT or not args.output.is_relative_to(OUTPUT_ROOT):
        parser.error(f"--output은 {OUTPUT_ROOT}의 하위 경로여야 합니다.")
    if not args.worker and not args.list_images and args.output.exists():
        parser.error(f"새 결과 디렉터리를 지정하세요: {args.output}")
    return args


def select_images(annotation, limit, seed):
    """로컬 이미지 유무와 독립적으로 전체 Annotation에서 고정 표본을 선택한다."""
    images = sorted(annotation["images"], key=lambda image: image["id"])
    ids = [image["id"] for image in images]
    if len(ids) != COCO_COUNT or len(set(ids)) != COCO_COUNT:
        raise SystemExit("instances_val2017.json에 고유한 이미지 5000개가 필요합니다.")
    for image in images:
        if image["file_name"] != f'{image["id"]:012d}.jpg':
            raise SystemExit("COCO val2017 이미지 파일명과 ID가 일치하지 않습니다.")
    if limit == COCO_COUNT:
        return images
    return sorted(random.Random(seed).sample(images, limit), key=lambda image: image["id"])


def prepare_dataset(args, annotation_path, annotation, images):
    """원본 이미지·가중치·Annotation의 복사본과 YOLO Loader용 라벨을 새 결과 경로에 만든다."""
    if not args.model.is_file() or args.model.suffix.lower() != ".pt":
        raise SystemExit(f"로컬 .pt 가중치가 없습니다: {args.model}")
    source_dir = args.data / "val2017"
    sources = [source_dir / image["file_name"] for image in images]
    missing = [p for p in sources if not p.is_file() or not p.resolve().is_relative_to(PROJECT_ROOT)]
    if missing:
        raise SystemExit(f"평가 이미지 {len(missing)}개가 없거나 프로젝트 외부에 있습니다. 첫 경로: {missing[0]}. 다운로드하지 않습니다.")
    categories = sorted(annotation["categories"], key=lambda cat: cat["id"])
    class_map = {cat["id"]: i for i, cat in enumerate(categories)}
    names = [cat["name"] for cat in categories]
    if len(class_map) != 80 or len(names) != 80:
        raise SystemExit("COCO 80개 클래스 Annotation이 필요합니다.")
    selected = {image["id"]: image for image in images}
    labels = defaultdict(list)
    for ann in annotation["annotations"]:
        image = selected.get(ann["image_id"])
        if image is None or ann["iscrowd"]:
            continue
        # Loader용 정규화 xywh. 실제 COCO 매칭은 아래에 보존하는 공식 JSON을 직접 사용한다.
        x, y, w, h = ann["bbox"]
        width, height = image["width"], image["height"]
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x + w, width), min(y + h, height)
        if right > left and bottom > top:
            coords = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                      (right - left) / width, (bottom - top) / height)
            labels[image["id"]].append(f'{class_map[ann["category_id"]]} ' + " ".join(f"{v:.10f}" for v in coords))
    if not any(labels.values()):
        raise SystemExit("선택한 이미지에 평가 가능한 정답 박스가 없습니다.")
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.output / "coco"
    image_dir, label_dir = dataset / "images/val2017", dataset / "labels/val2017"
    for directory in (image_dir, label_dir, dataset / "annotations"):
        directory.mkdir(parents=True)
    image_hashes = {}
    for image, source in zip(images, sources):
        target = image_dir / source.name
        shutil.copyfile(source, target)
        image_hashes[source.name] = sha256_file(target)
        rows = labels[image["id"]]
        (label_dir / target.with_suffix(".txt").name).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    shutil.copyfile(annotation_path, dataset / "annotations/instances_val2017.json")
    shutil.copyfile(args.model, args.output / "model.pt")
    (dataset / "val2017.txt").write_text("".join(f"./images/val2017/{name}\n" for name in image_hashes), encoding="utf-8")
    # JSON은 유효한 YAML이며 다운로드 스크립트/원격 경로가 없는 로컬 설정을 생성한다.
    write_json(dataset / "data.yaml", {"path": str(dataset), "train": None, "val": "val2017.txt", "names": names})
    manifest = {
        "dataset": "COCO val2017", "scope": "full_5000" if args.limit == COCO_COUNT else "fixed_subset",
        "selection_seed": args.seed, "image_count": len(images), "image_ids": list(selected),
        "image_sha256": image_hashes, "category_ids": list(class_map), "class_names": names,
        "annotation_sha256": sha256_file(dataset / "annotations/instances_val2017.json"),
        "model_sha256": sha256_file(args.output / "model.pt"), "source_model": str(args.model),
        "source_annotation": str(annotation_path),
    }
    write_json(args.output / "manifest.json", manifest)
    return manifest


def run_worker(args):
    """설치 버전에 맞춘 실제 Validator를 실행하고 모든 native forward의 조건을 확인한다."""
    start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    output = args.output / args.worker
    output.mkdir(exist_ok=False)
    manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    dataset = args.output / "coco"
    model_path = args.output / "model.pt"
    if sha256_file(model_path) != manifest["model_sha256"] or sha256_file(dataset / "annotations/instances_val2017.json") != manifest["annotation_sha256"]:
        raise RuntimeError("공통 가중치 또는 Annotation의 해시가 다릅니다.")
    for name, digest in manifest["image_sha256"].items():
        if sha256_file(dataset / "images/val2017" / name) != digest:
            raise RuntimeError(f"공통 이미지 해시가 다릅니다: {name}")
    cache = output / "cache"
    for directory in (cache / "ultralytics", cache / "tmp"):
        directory.mkdir(parents=True)
    os.environ.update({
        "YOLO_CONFIG_DIR": str(cache / "ultralytics"), "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
        "XDG_CACHE_HOME": str(cache), "MPLCONFIGDIR": str(cache / "matplotlib"),
        "TORCH_HOME": str(cache / "torch"), "TMPDIR": str(cache / "tmp"), "CUDA_CACHE_DISABLE": "1",
    })
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.data.converter import coco80_to_coco91_class
    from ultralytics.utils import AUTOINSTALL, ONLINE, RANK

    if ultralytics.__version__ != ULTRALYTICS_VERSION or RANK != -1:
        raise RuntimeError(f"검토된 Ultralytics {ULTRALYTICS_VERSION} 단일 프로세스 Validation이 필요합니다.")
    if AUTOINSTALL or ONLINE:
        raise RuntimeError("Ultralytics 오프라인/자동 설치 차단 설정 불일치")
    ultralytics.settings.update({"datasets_dir": str(cache / "datasets"), "weights_dir": str(cache / "weights"),
                                 "runs_dir": str(cache / "runs"), "sync": False})
    if coco80_to_coco91_class() != manifest["category_ids"]:
        raise RuntimeError("COCO 클래스 ID 매핑 불일치")
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    requested = set_policy(torch, args, args.worker)
    device = f"cuda:{int(args.device)}"
    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available() or not torch.backends.cudnn.enabled:
        raise RuntimeError("CUDA와 cuDNN을 사용할 수 없습니다.")
    yolo = YOLO(str(model_path), task="detect")
    yolo.model.float()
    if yolo.task != "detect" or dict(yolo.names) != dict(enumerate(manifest["class_names"])):
        raise RuntimeError("COCO 80클래스 탐지 모델이 필요합니다.")
    observations = {"after_model_load": verify_runtime_settings(torch, args), "warmup_forwards": 0,
                    "evaluation_forwards": 0}
    input_hash = hashlib.sha256()
    evaluated = []

    class PolicyValidator(DetectionValidator):
        evaluating = False

        def get_model(self, model, trainer=None):
            observations["before_backend"] = verify_runtime_settings(torch, args)
            self.native = super().get_model(model, trainer)
            return self.native

        def get_dataloader(self, dataset_path, batch_size):
            # Backend 초기화와 fusion의 FLOPs 프로파일링 이후, warm-up 전에 설치한다.
            loader = super().get_dataloader(dataset_path, batch_size)
            observations["before_warmup"] = verify_runtime_settings(torch, args)
            self.native.register_forward_pre_hook(self.check_forward)
            return loader

        def check_forward(self, module, inputs):
            actual = verify_runtime_settings(torch, args)
            tensor = inputs[0]
            if (str(tensor.device) != device or tensor.dtype != torch.float32
                    or list(tensor.shape) != [1, 3, 640, 640] or torch.is_autocast_enabled("cuda") or module.training):
                raise RuntimeError("실제 native forward의 장치, FP32, shape, AMP 또는 eval 모드 불일치")
            phase = "evaluation" if self.evaluating else "warmup"
            observations[f"{phase}_forwards"] += 1
            observations[f"{phase}_policy"] = actual

        def init_metrics(self, model):
            observations["after_warmup"] = verify_runtime_settings(torch, args)
            if observations["warmup_forwards"] != 1 or model.format != "pt" or model.fp16 or self.device.type != "cuda":
                raise RuntimeError("PyTorch CUDA FP32 Warm-up 확인 실패")
            observations["model"] = verify_model(torch, model.model, device)
            observations["actual_half"] = bool(model.fp16)
            super().init_metrics(model)
            actual = {key: getattr(self.args, key) for key in SETTINGS if key not in ("half", "quantize")}
            expected_settings = {key: SETTINGS[key] for key in actual}
            if actual != expected_settings or self.args.quantize is not None:
                raise RuntimeError(f"Validator 실제 평가 조건 불일치: {actual}")
            observations["actual_settings"] = actual
            expected = list(manifest["image_sha256"])
            if ([Path(p).name for p in self.dataloader.dataset.im_files] != expected
                    or not self.is_coco or self.coco_labels is None or self.end2end):
                raise RuntimeError("검증 이미지 목록, 원본 COCO Annotation 또는 외부 NMS 설정 불일치")
            self.evaluating = True

        def preprocess(self, batch):
            name = Path(batch["im_file"][0]).name
            evaluated.append(name)
            # GPU 전송 전 동일 uint8 입력과 이미지 순서를 비교한다.
            if batch["img"].dtype != torch.uint8 or list(batch["img"].shape) != [1, 3, 640, 640]:
                raise RuntimeError("Loader의 uint8 배치 조건 불일치")
            input_hash.update(name.encode())
            input_hash.update(batch["img"].contiguous().numpy().tobytes())
            return super().preprocess(batch)

        def postprocess(self, preds):
            decoded = preds[0] if isinstance(preds, (tuple, list)) else preds
            if self.end2end or decoded.shape[-1] == 6:
                raise RuntimeError("외부 NMS를 우회하는 출력이 관찰되었습니다.")
            return super().postprocess(preds)

        def eval_json(self, stats):
            # 내장 COCO Annotation 기반 계산을 사용하고, 선택 의존성 자동 설치/조용한 fallback을 피한다.
            return stats

    settings = {**SETTINGS, "device": args.device, "data": str(dataset / "data.yaml"), "model": str(model_path)}
    validator = PolicyValidator(args=settings, save_dir=output)
    observations["after_validator_init"] = verify_runtime_settings(torch, args)
    validator(model=yolo.model)
    observations["after_validation"] = verify_runtime_settings(torch, args)
    count = manifest["image_count"]
    if (validator.seen != count or evaluated != list(manifest["image_sha256"])
            or observations["evaluation_forwards"] != count):
        raise RuntimeError("평가 이미지 수/순서 또는 실제 forward 수가 다릅니다.")
    if not (output / "predictions.json").exists():
        write_json(output / "predictions.json", [])
    report = {
        "command": [sys.executable, *sys.argv], "started_at_utc": started_at,
        "policy": args.worker, "requested_policy": requested,
        "scope": manifest["scope"], "actual_image_count": validator.seen,
        "metric_implementation": "Ultralytics DetectionValidator COCO annotation matching and DetMetrics",
        "official_coco_api_run": False,
        "metrics": dict(zip(METRIC_NAMES, map(float, validator.metrics.mean_results()))),
        "settings": SETTINGS, "actual_quantize": validator.args.quantize, "actual_half": observations["actual_half"],
        "actual_device": str(validator.device), "device_name": torch.cuda.get_device_name(validator.device),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
        "dependencies": {name: importlib.metadata.version(name) for name in
                         ("torchvision", "numpy", "opencv-python-headless")},
        "cudnn_version": torch.backends.cudnn.version(), "threads": args.threads, "interop_threads": args.interop_threads,
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "iou_ap_thresholds": [round(float(x), 2) for x in validator.iouv], "external_nms": True, "multi_label_nms": True,
        "observations": observations, "preprocessed_uint8_sha256": input_hash.hexdigest(),
        "model_sha256": manifest["model_sha256"], "annotation_sha256": manifest["annotation_sha256"],
        "speed_ms_per_image": validator.speed, "elapsed_seconds": time.perf_counter() - start,
    }
    if args.reference:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        ground_truth = COCO(str(dataset / "annotations/instances_val2017.json"))
        if validator.jdict:
            detections = ground_truth.loadRes(str(output / "predictions.json"))
        else:
            detections = COCO()
            detections.dataset = {"images": ground_truth.dataset["images"],
                                  "categories": ground_truth.dataset["categories"], "annotations": []}
            detections.createIndex()
        reference = COCOeval(ground_truth, detections, "bbox")
        reference.params.imgIds = manifest["image_ids"]
        reference.evaluate()
        reference.accumulate()
        reference.summarize()
        report["official_coco_api_run"] = True
        report["reference_metrics"] = {"mAP50-95": float(reference.stats[0]), "mAP50": float(reference.stats[1])}
        report["reference_version"] = importlib.metadata.version("pycocotools")
        report["elapsed_seconds"] = time.perf_counter() - start
    write_json(output / "summary.json", report)


def main():
    args = parse_args()
    if args.reference and importlib.util.find_spec("pycocotools") is None:
        raise SystemExit("--reference에는 로컬 pycocotools가 필요합니다. 자동 설치하지 않습니다.")
    if args.worker:
        run_worker(args)
        return
    annotation_path = args.data / "annotations/instances_val2017.json"
    if not annotation_path.is_file() or not annotation_path.resolve().is_relative_to(PROJECT_ROOT):
        raise SystemExit(f"로컬 COCO Annotation이 없습니다: {annotation_path}. 다운로드하지 않습니다.")
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = select_images(annotation, args.limit, args.seed)
    if args.list_images:
        for image in images:
            print(image["file_name"])
        return
    manifest = prepare_dataset(args, annotation_path, annotation, images)
    reports = {}
    for policy in POLICIES:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", policy,
                   "--output", str(args.output), "--device", args.device, "--threads", str(args.threads),
                   "--interop-threads", str(args.interop_threads)]
        if args.reference:
            command.append("--reference")
        subprocess.run(command, check=True, cwd=PROJECT_ROOT)
        reports[policy] = json.loads((args.output / policy / "summary.json").read_text(encoding="utf-8"))
    ieee, tf32 = (reports[p] for p in POLICIES)
    for key in ("actual_image_count", "preprocessed_uint8_sha256", "model_sha256", "annotation_sha256", "settings", "actual_device"):
        if ieee[key] != tf32[key]:
            raise RuntimeError(f"정책 간 공통 조건 불일치: {key}")
    if ieee["observations"]["model"] != tf32["observations"]["model"]:
        raise RuntimeError("정책 간 실제 모델 파라미터/버퍼가 다릅니다.")
    comparison = {
        "command": [sys.executable, *sys.argv], "scope": manifest["scope"],
        "actual_image_count": manifest["image_count"], "metric_implementation": ieee["metric_implementation"],
        "official_coco_api_run": args.reference, "policies": {p: reports[p]["metrics"] for p in POLICIES},
        "delta_tf32_minus_ieee": {key: tf32["metrics"][key] - ieee["metrics"][key] for key in METRIC_NAMES},
    }
    if args.reference:
        comparison["reference_metrics"] = {p: reports[p]["reference_metrics"] for p in POLICIES}
        comparison["reference_delta_tf32_minus_ieee"] = {
            key: tf32["reference_metrics"][key] - ieee["reference_metrics"][key] for key in ("mAP50", "mAP50-95")
        }
    write_json(args.output / "comparison.json", comparison)
    print(f"결과: {args.output / 'comparison.json'}")


if __name__ == "__main__":
    main()
