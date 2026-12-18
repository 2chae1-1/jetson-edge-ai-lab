"""Jetson에서 로컬 이미지와 질문을 입력받아 답변을 생성한다."""

import argparse
from pathlib import Path

from common import PROJECT_ROOT
from inference import run_inference


RESULT_DIR = PROJECT_ROOT / "results/vlm/inference"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="프로젝트 내부 이미지 파일 경로")
    parser.add_argument("--question", required=True, help="이미지에 대한 질문")
    args = parser.parse_args()
    run_inference(args.image, args.question, result_dir=RESULT_DIR, purpose="이미지 질의응답")


if __name__ == "__main__":
    main()
