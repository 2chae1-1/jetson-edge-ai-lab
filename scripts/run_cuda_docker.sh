#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="nvcr.io/nvidia/l4t-cuda:12.6.11-runtime"
DOCKER_CMD=(docker)

if [[ $# -eq 1 && $1 == --sudo ]]; then
    DOCKER_CMD=(sudo docker)
elif [[ $# -ne 0 ]]; then
    echo "사용법: $0 [--sudo]" >&2
    exit 1
fi

cd -- "$PROJECT_ROOT"

if [[ ! -f build/vector_add || ! -x build/vector_add ]]; then
    cat >&2 <<'EOF'
오류: build/vector_add 실행 파일이 없거나 실행 권한이 없습니다.
프로젝트 루트에서 다음 명령으로 빌드하세요:
  mkdir -p build
  TMPDIR="$PWD/build" /usr/local/cuda/bin/nvcc -arch=sm_87 src/cuda/vector_add.cu -o build/vector_add
EOF
    exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
    echo '오류: docker 명령을 찾을 수 없습니다. Docker 설치 상태를 확인하세요.' >&2
    exit 1
fi

if ! "${DOCKER_CMD[@]}" info >/dev/null; then
    echo '오류: Docker 데몬에 접근할 수 없습니다. 일반 SSH 터미널에서 데몬 상태와 Docker 소켓 권한을 확인하세요.' >&2
    if [[ ${#DOCKER_CMD[@]} -eq 1 ]]; then
        echo '소켓 권한 오류라면 직접 sudo 사용을 승인할 때만 ./scripts/run_cuda_docker.sh --sudo 로 다시 실행하세요.' >&2
    fi
    exit 1
fi

if ! "${DOCKER_CMD[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "오류: 로컬 이미지 $IMAGE 을 확인할 수 없습니다. 자동 다운로드하지 않습니다." >&2
    echo '이미지 목록을 확인하고, 이미지가 없다면 다운로드 및 프로젝트 외부 저장 승인을 별도로 받은 후 준비하세요.' >&2
    exit 1
fi

exec "${DOCKER_CMD[@]}" run --rm --pull=never \
    --runtime=nvidia \
    --network=none \
    --mount "type=bind,source=$PROJECT_ROOT,target=/workspace,readonly" \
    --workdir /workspace \
    --env CUDA_CACHE_DISABLE=1 \
    --entrypoint /workspace/build/vector_add \
    "$IMAGE"
