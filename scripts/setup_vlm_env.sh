#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$PROJECT_ROOT"

ENV_DIR="$PROJECT_ROOT/.venv-vlm"
if [[ -e "$ENV_DIR" || -L "$ENV_DIR" ]]; then
    echo '오류: 기존 .venv-vlm이 있어 중단합니다. 삭제하거나 덮어쓰지 않습니다.' >&2
    exit 1
fi
if [[ $# -ne 0 ]]; then
    echo "사용법: $0" >&2
    exit 1
fi

SYSTEM_PYTHON=/usr/bin/python3.10
BOOTSTRAP_PYZ="$PROJECT_ROOT/.cache/virtualenv.pyz"
REQUIREMENTS="$PROJECT_ROOT/requirements/vlm-jetson.txt"
CACHE_DIR="$PROJECT_ROOT/.cache/vlm"
WHEEL_DIR="$CACHE_DIR/wheels"

if [[ ! -f "$BOOTSTRAP_PYZ" || ! -f "$REQUIREMENTS" ]]; then
    echo '오류: 기존 virtualenv.pyz 또는 VLM 의존성 명세가 없습니다.' >&2
    exit 1
fi

# pip HTTP 캐시의 본문 경로, 원래 휠 이름, 확인한 SHA-256 순서.
WHEEL_SPECS=(
    '4/3/6/1/5/43615cc321369c655c0bdc8ce0ded30803546c6c59e00eb5c8914c21.body|torch-2.8.0-cp310-cp310-linux_aarch64.whl|62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc'
    '7/1/7/7/7/7177749e314da64d827abf3d17cbd1379ef0c35e0517aea4ab68ec8d.body|torchvision-0.23.0-cp310-cp310-linux_aarch64.whl|907c4c1933789645ebb20dd9181d40f8647978e6bd30086ae7b01febb937d2d1'
    '3/1/8/8/8/318883eb1c1ff45fcdd3a9e0cb9fcba4ceb6481500a5f8ad9aa27337.body|numpy-1.26.4-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl|d209d8969599b27ad20994c8e41936ee0964e6da07478d6c35016bc386b66ad4'
)

# 기존 YOLO 캐시는 읽기만 한다. 모든 원본 검증을 마친 뒤 복사한다.
"$SYSTEM_PYTHON" -I -B - "$PROJECT_ROOT" "${WHEEL_SPECS[@]}" <<'PY'
from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile
import platform
import sys

if sys.version_info[:2] != (3, 10) or platform.machine() != "aarch64":
    raise SystemExit("오류: Python 3.10 및 aarch64 Jetson 환경이 필요합니다.")

root = Path(sys.argv[1])
wheel_dir = root / ".cache/vlm/wheels"
for path in (root / ".cache", root / ".cache/vlm", wheel_dir):
    if path.is_symlink():
        raise SystemExit(f"오류: 심볼릭 링크인 저장 경로: {path}")

def verify_wheel(path, filename, expected_hash):
    if not path.is_file() or path.is_symlink():
        raise SystemExit(f"오류: 휠 파일이 없거나 심볼릭 링크입니다: {path}")
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_hash:
        raise SystemExit(f"오류: SHA-256 불일치: {path}")

    name, version, python_tag, abi_tag, platform_tags = filename.removesuffix(".whl").split("-")
    dist_info = f"{name}-{version}.dist-info"
    with ZipFile(path) as wheel:
        metadata = BytesParser().parsebytes(wheel.read(f"{dist_info}/METADATA"))
        wheel_metadata = BytesParser().parsebytes(wheel.read(f"{dist_info}/WHEEL"))
    expected_tags = {f"{python_tag}-{abi_tag}-{tag}" for tag in platform_tags.split(".")}
    if (metadata["Name"] != name or metadata["Version"] != version
            or set(wheel_metadata.get_all("Tag", [])) != expected_tags):
        raise SystemExit(f"오류: 휠 이름·버전·태그 불일치: {path}")
    print(f"검증 PASS: {filename} ({expected_hash})")

specs = [spec.split("|") for spec in sys.argv[2:]]
for relative_path, filename, expected_hash in specs:
    source = root / ".cache/pip/http-v2" / relative_path
    verify_wheel(source, filename, expected_hash)
    destination = wheel_dir / filename
    if destination.exists() or destination.is_symlink():
        verify_wheel(destination, filename, expected_hash)

wheel_dir.mkdir(parents=True, exist_ok=True)
for relative_path, filename, expected_hash in specs:
    source = root / ".cache/pip/http-v2" / relative_path
    destination = wheel_dir / filename
    if not destination.exists():
        with source.open("rb") as original, destination.open("xb") as copied:
            copyfileobj(original, copied)
    verify_wheel(destination, filename, expected_hash)
PY

# 외부 pip/virtualenv 설정과 기존 가상환경의 Python 경로를 배제한다.
for variable in "${!PIP_@}" "${!VIRTUALENV_@}"; do
    unset "$variable"
done
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE VIRTUAL_ENV __PYVENV_LAUNCHER__
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export TMPDIR="$CACHE_DIR/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$CACHE_DIR/xdg-cache"
export XDG_CONFIG_HOME="$CACHE_DIR/xdg-config"
export XDG_DATA_HOME="$CACHE_DIR/xdg-data"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_REQUIRE_VIRTUALENV=true
export VIRTUALENV_OVERRIDE_APP_DATA="$CACHE_DIR/virtualenv"
export VIRTUALENV_CONFIG_FILE=/dev/null
for directory in "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
    "$PIP_CACHE_DIR" "$VIRTUALENV_OVERRIDE_APP_DATA"; do
    if [[ -L "$directory" ]]; then
        echo "오류: 심볼릭 링크인 저장 경로: $directory" >&2
        exit 1
    fi
    mkdir -p -- "$directory"
done

# mkdir로 새 환경 경로를 확보해 이미 있는 환경과 동시 실행을 보호한다.
mkdir -- "$ENV_DIR"
"$SYSTEM_PYTHON" -I -B "$BOOTSTRAP_PYZ" \
    --python "$SYSTEM_PYTHON" --app-data "$VIRTUALENV_OVERRIDE_APP_DATA" \
    --no-download --no-periodic-update "$ENV_DIR"

PYTHON="$ENV_DIR/bin/python"
"$PYTHON" -I -B - "$ENV_DIR" <<'PY'
from pathlib import Path
import site
import sys

env = Path(sys.argv[1]).resolve()
config = (env / "pyvenv.cfg").read_text().splitlines()
if (Path(sys.prefix).resolve() != env or sys.prefix == sys.base_prefix
        or "include-system-site-packages = false" not in config
        or site.ENABLE_USER_SITE):
    raise SystemExit("오류: 격리된 .venv-vlm 환경이 아닙니다.")
PY

# 직접 지정한 로컬 휠과 버전 제약을 한 번에 해결한다.
# torch, torchvision, numpy의 PyPI 후보로 전환할 수 없으며 충돌 시 실패한다.
WHEEL_URLS=()
for spec in "${WHEEL_SPECS[@]}"; do
    IFS='|' read -r relative_path filename expected_hash <<< "$spec"
    wheel_url=$("$PYTHON" -I -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$WHEEL_DIR/$filename")
    WHEEL_URLS+=("$wheel_url#sha256=$expected_hash")
done
"$PYTHON" -I -B -m pip install \
    --index-url https://pypi.org/simple --only-binary=:all: \
    --requirement "$REQUIREMENTS" --constraint "$REQUIREMENTS" \
    "${WHEEL_URLS[@]}"

"$PYTHON" -I -B -m pip check
"$PYTHON" -I -B - "$ENV_DIR" "$REQUIREMENTS" "$WHEEL_DIR" "${WHEEL_SPECS[@]}" <<'PY'
from importlib import metadata
from pathlib import Path
import json
import sys

env, requirements, wheel_dir = map(Path, sys.argv[1:4])
for dist in metadata.distributions():
    location = Path(dist.locate_file("")).resolve()
    if not location.is_relative_to(env.resolve()):
        raise SystemExit(f"오류: 외부 패키지 설치 위치: {dist.metadata['Name']} ({location})")

for line in requirements.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, expected = line.split("==")
    dist = metadata.distribution(name)
    location = Path(dist.locate_file("")).resolve()
    if dist.version != expected:
        raise SystemExit(f"오류: {name} 기대 버전 {expected}, 설치 버전 {dist.version}")
    print(f"{name}=={dist.version} ({location})")

for spec in sys.argv[4:]:
    _, filename, expected_hash = spec.split("|")
    name = filename.split("-")[0]
    direct_url = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}")
    archive_hash = direct_url.get("archive_info", {}).get("hashes", {}).get("sha256")
    if direct_url.get("url") != (wheel_dir / filename).as_uri() or archive_hash != expected_hash:
        raise SystemExit(f"오류: 검증된 로컬 휠의 설치 출처 불일치: {name}")
print("주요 패키지 버전·설치 위치·로컬 휠 출처 검증 PASS")
PY

echo 'VLM 환경 설치 및 메타데이터 검증 완료. 모델 로드와 GPU 추론은 후속 단계에서 확인합니다.'
