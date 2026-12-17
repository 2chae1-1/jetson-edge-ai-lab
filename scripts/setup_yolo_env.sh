#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"

# 기존 환경은 정상 여부와 관계없이 그대로 보존한다. 끊어진 심볼릭 링크도 보호한다.
if [[ -e .venv || -L .venv ]]; then
    echo '오류: 기존 .venv가 있어 중단합니다. 삭제하거나 덮어쓰지 않습니다.' >&2
    exit 1
fi

if [[ $# -ne 0 ]]; then
    echo "사용법: $0" >&2
    exit 1
fi

command -v python3.10 >/dev/null
command -v curl >/dev/null
python3.10 -B - <<'PY'
import platform
import sys

if sys.version_info[:2] != (3, 10) or platform.machine() != "aarch64":
    raise SystemExit("오류: Python 3.10 및 aarch64 Jetson 환경이 필요합니다.")
PY

export TMPDIR="$PROJECT_ROOT/.cache/tmp"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export VIRTUALENV_OVERRIDE_APP_DATA="$PROJECT_ROOT/.cache/virtualenv"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export PYTHONDONTWRITEBYTECODE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_REQUIRE_VIRTUALENV=true
# 사용자 pip 설정이 설치 위치나 추가 인덱스를 바꾸지 않도록 한다.
export PIP_CONFIG_FILE=/dev/null
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_TARGET PIP_PREFIX PIP_USER
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$VIRTUALENV_OVERRIDE_APP_DATA"

VIRTUALENV_PYZ="$PROJECT_ROOT/.cache/virtualenv.pyz"
if [[ ! -f "$VIRTUALENV_PYZ" ]]; then
    curl --fail --location \
        https://bootstrap.pypa.io/virtualenv/3.10/virtualenv.pyz \
        --output "$VIRTUALENV_PYZ.part"
    mv -- "$VIRTUALENV_PYZ.part" "$VIRTUALENV_PYZ"
fi

python3.10 "$VIRTUALENV_PYZ" \
    --python python3.10 \
    --system-site-packages --no-download --no-periodic-update \
    "$PROJECT_ROOT/.venv"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
REQUIREMENTS="$PROJECT_ROOT/requirements/yolo-jetson.txt"
TORCH_PACKAGES=()
GENERAL_PACKAGES=()
while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    case "$line" in
        torch==*|torchvision==*) TORCH_PACKAGES+=("$line") ;;
        *) GENERAL_PACKAGES+=("$line") ;;
    esac
done < "$REQUIREMENTS"

# 시스템의 동명 패키지를 재사용하지 않고 Jetson 빌드를 새 가상환경 안에 설치한다.
# 일반 패키지의 의존성 해결 시에도 같은 버전을 제약하며 업그레이드하지 않는다.
"$PYTHON" -m pip install --ignore-installed --no-deps \
    --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 \
    "${TORCH_PACKAGES[@]}"
"$PYTHON" -m pip install \
    --index-url https://pypi.org/simple \
    --constraint "$REQUIREMENTS" "${GENERAL_PACKAGES[@]}"

"$PYTHON" -m pip check
"$PYTHON" - "$REQUIREMENTS" <<'PY'
from importlib import metadata
from pathlib import Path
import sys

for line in Path(sys.argv[1]).read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, expected = line.split("==")
    actual = metadata.version(name)
    print(f"{name}=={actual}")
    if actual != expected:
        raise SystemExit(f"오류: {name} 기대 버전 {expected}, 설치 버전 {actual}")
print("주요 패키지 버전 검증 PASS")
PY

echo '환경 설치 및 메타데이터 검증 완료. CUDA 동작은 일반 SSH 터미널에서 별도로 확인하세요.'
