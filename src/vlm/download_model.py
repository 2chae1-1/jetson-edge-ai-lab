"""명시적으로 요청한 경우 고정 리비전의 Qwen3-VL 모델을 다운로드한다."""

import argparse
from pathlib import Path

from common import (
    MODEL_CACHE, MODEL_DIR, MODEL_FILES, MODEL_ID, MODEL_REVISION,
    WEIGHT_SHA256, configure_environment, project_path, sha256_file,
    verify_model_files,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="모델 다운로드 실행")
    args = parser.parse_args()
    if not args.download:
        parser.error("다운로드하려면 --download를 명시해야 합니다.")

    configure_environment(offline=False)
    project_path(MODEL_DIR)
    from huggingface_hub import snapshot_download

    print(f"모델: {MODEL_ID}@{MODEL_REVISION}", flush=True)
    print(f"대상 파일: {len(MODEL_FILES)}개, {sum(MODEL_FILES.values()):,} bytes", flush=True)
    snapshot = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=MODEL_CACHE,
        allow_patterns=list(MODEL_FILES),
        max_workers=1,
        token=False,
    )
    if Path(snapshot).resolve() != MODEL_DIR.resolve():
        raise RuntimeError(f"예상한 리비전의 스냅샷 경로와 다릅니다: {snapshot}")
    verify_model_files()
    if sha256_file(MODEL_DIR / "model.safetensors") != WEIGHT_SHA256:
        raise RuntimeError("model.safetensors SHA-256 불일치")

    print(f"파일 크기 및 가중치 SHA-256 검증 PASS: {MODEL_DIR}", flush=True)


if __name__ == "__main__":
    main()
