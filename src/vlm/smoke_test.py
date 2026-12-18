"""Jetson에서 고정 조건의 로컬 Qwen3-VL 기능 검증을 수행한다."""

import argparse

from common import IMAGE_PATH, RESULT_DIR
from inference import run_inference


PROMPT = "이 이미지에 어떤 내용이 보이는지 한국어로 간단히 설명해 주세요."


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run_inference(IMAGE_PATH, PROMPT, result_dir=RESULT_DIR, purpose="기능 검증")


if __name__ == "__main__":
    main()
