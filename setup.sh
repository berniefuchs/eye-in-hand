#!/usr/bin/env bash
# Idempotent, sudo-free environment setup for the eye-in-hand project.
# Run ON THE JETSON from the repo root:   ./setup.sh
#
# What it does (each step is skipped if already done):
#   1. uv                 -> ~/.local/bin/uv
#   2. venv               -> ./.venv  (isolated, python 3.12, seeded with pip)
#   3. build-deps check   -> gcc, cmake, Python.h (ask the admin if missing)
#   4. eih + i2rt         -> uv pip install -e ~/i2rt -e .
#   5. pyzed              -> /usr/local/zed/get_python_api.py run with the venv python
#   6. re-apply pins      -> uv pip install again so numpy==2.2.6 (i2rt) wins
#   7. smoke test         -> import pyzed.sl, i2rt, mujoco, numpy, cv2, pupil_apriltags
#
# It never uses sudo, never touches system Python, /opt/ros or /usr/local/zed.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
REPO_ROOT="$(pwd)"
I2RT_DIR="${I2RT_DIR:-$HOME/i2rt}"
I2RT_URL="https://github.com/i2rt-robotics/i2rt.git"
ZED_API_SCRIPT="/usr/local/zed/get_python_api.py"
VENV="$REPO_ROOT/.venv"
PY="$VENV/bin/python"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[error] %s\033[0m\n' "$*" >&2; exit 1; }

if [ "$(id -u)" -eq 0 ]; then die "do not run setup.sh as root"; fi
export PATH="$HOME/.local/bin:$PATH"

# ---------------------------------------------------------------- 1. uv
log "uv"
if ! command -v uv >/dev/null 2>&1; then
    echo "installing uv to ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv not on PATH after install; add ~/.local/bin to PATH and re-run"
uv --version

# ---------------------------------------------------------------- 2. venv
log "virtualenv ($VENV)"
if [ -x "$PY" ]; then
    echo "exists: $("$PY" -c 'import sys; print(sys.version.split()[0], sys.executable)')"
else
    # Isolated (no system site-packages). --seed adds pip so the ZED installer can pip-install.
    uv venv --python 3.12 --seed "$VENV"
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
    || die "venv is not Python 3.12; delete .venv and re-run"

# ---------------------------------------------------------------- 3. build deps
log "build dependencies (needed to compile ruckig, pupil-apriltags, lgpio from source on aarch64)"
missing=()
command -v gcc  >/dev/null 2>&1 || missing+=("build-essential (gcc/g++/make)")
command -v cmake >/dev/null 2>&1 || missing+=("cmake")
if ! "$PY" - <<'PYEOF'
import os, sys, sysconfig
inc = sysconfig.get_paths()["include"]
sys.exit(0 if os.path.exists(os.path.join(inc, "Python.h")) else 1)
PYEOF
then missing+=("python3-dev (Python.h for $("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])'))"); fi
if [ "${#missing[@]}" -gt 0 ]; then
    echo
    echo "The following system packages are missing and I cannot install them without sudo."
    echo "Ask the Jetson admin to run:"
    echo "    sudo apt install build-essential cmake python3-dev"
    echo "Missing:"
    for m in "${missing[@]}"; do echo "    - $m"; done
    die "build dependencies missing (see SETUP.md, 'Admin TODO')"
fi
echo "gcc, cmake and Python.h found"

# ---------------------------------------------------------------- 4. i2rt + eih
log "i2rt ($I2RT_DIR)"
if [ -d "$I2RT_DIR/.git" ]; then
    echo "exists: $(git -C "$I2RT_DIR" rev-parse --short HEAD) ($(git -C "$I2RT_DIR" log -1 --format=%cd --date=short))"
else
    git clone "$I2RT_URL" "$I2RT_DIR"
fi

log "installing i2rt and eih (editable) into the venv"
# i2rt pins numpy==2.2.6 and needs ruckig built from source (no aarch64 wheel).
# On aarch64 it also pulls rpi-lgpio/lgpio (Raspberry Pi GPIO) via a PEP 508 marker;
# that compiles with the build deps above and is never imported by this project.
if ! uv pip install --python "$PY" -e "$I2RT_DIR" -e "$REPO_ROOT"; then
    echo
    warn "uv pip install failed. Common causes:"
    warn "  * a package built from source (ruckig, pupil-apriltags, lgpio) -> see the compiler error above"
    warn "  * rpi-lgpio marker on aarch64 -> paste the error into the WSL session, we add an override"
    die "dependency install failed"
fi

# ---------------------------------------------------------------- 5. pyzed
log "pyzed (ZED SDK Python API)"
if "$PY" -c 'import pyzed.sl' >/dev/null 2>&1; then
    echo "already installed: pyzed $("$PY" -c 'import pyzed.sl as sl; print(sl.Camera.get_sdk_version())' 2>/dev/null || echo '?')"
else
    [ -f "$ZED_API_SCRIPT" ] || die "$ZED_API_SCRIPT not found: is the ZED SDK installed?"
    # The installer downloads a wheel next to itself / into the cwd and pip-installs it into
    # the interpreter that runs it. /usr/local/zed is not writable for us, so run a copy of
    # the script from a scratch directory with the venv's python.
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/pyzed.XXXXXX")"
    cp "$ZED_API_SCRIPT" "$tmp/get_python_api.py"
    set +e
    ( cd "$tmp" && "$PY" get_python_api.py )
    rc=$?
    set -e
    if ! "$PY" -c 'import pyzed.sl' >/dev/null 2>&1; then
        whl="$(ls "$tmp"/pyzed-*.whl 2>/dev/null | head -n 1 || true)"
        if [ -n "$whl" ]; then
            echo "installer exited with $rc; installing the downloaded wheel: $(basename "$whl")"
            "$PY" -m pip install --ignore-installed "$whl"
        else
            rm -rf "$tmp"
            die "get_python_api.py failed (exit $rc) and left no wheel; paste the output above into the WSL session"
        fi
    fi
    rm -rf "$tmp"
    find "$REPO_ROOT" -maxdepth 1 -name 'pyzed-*.whl' -delete
fi

# ---------------------------------------------------------------- 6. re-apply pins
log "re-applying dependency pins (the pyzed installer may have bumped numpy)"
uv pip install --python "$PY" -e "$I2RT_DIR" -e "$REPO_ROOT" >/dev/null
echo "numpy $("$PY" -c 'import numpy; print(numpy.__version__)') (i2rt pins 2.2.6)"

# ---------------------------------------------------------------- 7. smoke test
log "smoke test"
"$PY" - <<'PYEOF'
import importlib, importlib.metadata as md, sys

checks = [
    ("pyzed.sl",        lambda m: m.Camera.get_sdk_version()),
    ("i2rt",            lambda m: md.version("i2rt")),
    ("mujoco",          lambda m: m.__version__),
    ("numpy",           lambda m: m.__version__),
    ("cv2",             lambda m: m.__version__),
    ("pupil_apriltags", lambda m: md.version("pupil-apriltags")),
    ("scipy",           lambda m: m.__version__),
    ("rerun",           lambda m: m.__version__),
    ("eih",             lambda m: m.__version__),
]
failed = []
for name, ver in checks:
    try:
        mod = importlib.import_module(name)
        try:
            v = ver(mod)
        except Exception as e:  # version lookup is best-effort
            v = f"? ({e.__class__.__name__})"
        print(f"  OK   {name:16s} {v}")
    except Exception as e:
        failed.append(name)
        print(f"  FAIL {name:16s} {e.__class__.__name__}: {e}")
print()
print("python:", sys.version.split()[0], sys.executable)
if failed:
    print("smoke test FAILED for:", ", ".join(failed))
    sys.exit(1)
print("smoke test passed")
PYEOF

echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "First camera test:    python scripts/camera_tag_test.py"
