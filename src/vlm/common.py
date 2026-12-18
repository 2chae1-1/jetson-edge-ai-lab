"""Lab 05-B의 고정 모델 리비전 및 프로젝트 내부 경로 설정."""

import hashlib
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
MODEL_CACHE = PROJECT_ROOT / "models/vlm/hub"
MODEL_DIR = MODEL_CACHE / "models--Qwen--Qwen3-VL-2B-Instruct/snapshots" / MODEL_REVISION
CACHE_DIR = PROJECT_ROOT / ".cache/vlm"
IMAGE_PATH = PROJECT_ROOT / ".cache/samples/bus.jpg"
RESULT_DIR = PROJECT_ROOT / "results/vlm/smoke_test"

# 공식 Hub API의 파일 크기(byte). AutoProcessor 초기화에 video 설정도 필요하다.
MODEL_FILES = {
    "config.json": 1505,
    "generation_config.json": 269,
    "model.safetensors": 4255140312,
    "chat_template.json": 5502,
    "tokenizer.json": 7032403,
    "tokenizer_config.json": 10868,
    "merges.txt": 1671839,
    "vocab.json": 2776833,
    "preprocessor_config.json": 390,
    "video_preprocessor_config.json": 385,
}
WEIGHT_SHA256 = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"


def project_path(path: Path) -> Path:
    if not path.resolve().is_relative_to(PROJECT_ROOT):
        raise RuntimeError(f"프로젝트 외부 경로입니다: {path}")
    return path


def configure_environment(*, offline: bool) -> None:
    """외부 라이브러리를 import하기 전에 저장 경로와 통신 정책을 설정한다."""
    paths = {
        "HF_HOME": CACHE_DIR / "huggingface",
        "HF_HUB_CACHE": MODEL_CACHE,
        "HUGGINGFACE_HUB_CACHE": MODEL_CACHE,
        "HF_ASSETS_CACHE": CACHE_DIR / "huggingface/assets",
        "HF_XET_CACHE": CACHE_DIR / "huggingface/xet",
        "HF_MODULES_CACHE": CACHE_DIR / "huggingface/modules",
        "XDG_CACHE_HOME": CACHE_DIR / "xdg-cache",
        "XDG_CONFIG_HOME": CACHE_DIR / "xdg-config",
        "XDG_DATA_HOME": CACHE_DIR / "xdg-data",
        "TORCH_HOME": CACHE_DIR / "torch",
        "CUDA_CACHE_PATH": CACHE_DIR / "cuda",
        "PYTORCH_KERNEL_CACHE_PATH": CACHE_DIR / "torch-kernels",
        "TRITON_CACHE_DIR": CACHE_DIR / "triton",
        "TORCHINDUCTOR_CACHE_DIR": CACHE_DIR / "torchinductor",
        "TMPDIR": CACHE_DIR / "tmp",
        "TMP": CACHE_DIR / "tmp",
        "TEMP": CACHE_DIR / "tmp",
    }
    for name, path in paths.items():
        project_path(path).mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for name in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"):
        os.environ.pop(name, None)
    os.environ.update({
        "HF_ENDPOINT": "https://huggingface.co",
        "HF_HUB_OFFLINE": "1" if offline else "0",
        "TRANSFORMERS_OFFLINE": "1" if offline else "0",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "HF_TOKEN_PATH": str(project_path(CACHE_DIR / "huggingface/token")),
    })


def verify_model_files() -> None:
    for filename, size in MODEL_FILES.items():
        path = project_path(MODEL_DIR / filename)
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"로컬 모델 파일 누락 또는 크기 불일치: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
