#!/usr/bin/env bash
# Installs everything the experiment needs: Blender, a Python environment, the
# assets, and the people and motions built from them.
#
#   bash setup.sh
#
# Needs Linux on x86-64, Python 3.11 or newer and 3 GB of disk, and for
# rendering at any speed a graphics card Cycles can use: NVIDIA (OptiX), Intel
# Arc (oneAPI, with the Level Zero GPU driver) or AMD (HIP). Without one it
# renders on the CPU, a minute or more a picture. Nothing is installed outside
# this folder except, where they are missing, a few system packages through apt.
#
# Everything goes into local/ here. ROBOT_HOME names another place for it, and
# ROBOT_CACHE another place for the downloaded archives alone (a disk that
# outlives the machine, say). PYTHON names the Python to build the environment
# from. ROBOT_BLENDER names a Blender already on the machine, such as
# /usr/bin/blender, to use instead of downloading one; it has to be 4.4 or
# newer, and its Python needs numpy and OpenImageIO (Blender's own downloads
# carry both). Steps already done are skipped, so it is safe to run again.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROBOT_HOME="${ROBOT_HOME:-$REPO/local}"
export ROBOT_CACHE="${ROBOT_CACHE:-$ROBOT_HOME/cache}"
PYTHON="${PYTHON:-python3}"

BLENDER_VERSION=4.5.16
BLENDER_ARCHIVE="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
BLENDER_URL="https://download.blender.org/release/Blender4.5/${BLENDER_ARCHIVE}"
BLENDER_SHA256=23432b064977908beb1ab4b7f32f024e7331105c875c187dce002aff84b10c11
BLENDER_AT_LEAST=4.4      # as src/paths.py says
BLENDER="${ROBOT_BLENDER:-$ROBOT_HOME/blender/blender}"
# What Blender is linked against that a bare server may lack, as Ubuntu and Debian name the packages.
BLENDER_NEEDS="libx11-6 libxi6 libxfixes3 libxrender1 libxext6 libxkbcommon0 libsm6 libice6 libgl1"

install_packages() {    # through apt, as root or with sudo; elsewhere it says what is missing
    if command -v apt-get >/dev/null; then
        local as_root=""
        [ "$(id -u)" = 0 ] || as_root="sudo"
        $as_root apt-get update -qq && $as_root apt-get install -y -qq "$@"
    else
        echo "   missing and to be installed by hand (Debian's names): $*"
    fi
}

mkdir -p "$ROBOT_HOME" "$ROBOT_CACHE/downloads"

if [ -n "${ROBOT_BLENDER:-}" ]; then
    echo "== Blender named by ROBOT_BLENDER: $ROBOT_BLENDER"
    BLENDER="$(command -v "$ROBOT_BLENDER")" || { echo "   no Blender at $ROBOT_BLENDER"; exit 1; }
else
    echo "== Blender $BLENDER_VERSION"
    archive="$ROBOT_CACHE/downloads/$BLENDER_ARCHIVE"
    if [ ! -x "$BLENDER" ]; then
        [ -f "$archive" ] || wget -q --show-progress -O "$archive" "$BLENDER_URL"
        echo "$BLENDER_SHA256  $archive" | sha256sum --check --quiet
        tar -xf "$archive" -C "$ROBOT_HOME"
        ln -sfn "blender-${BLENDER_VERSION}-linux-x64" "$ROBOT_HOME/blender"
    fi
    if ldd "$BLENDER" | grep -q "not found"; then
        # shellcheck disable=SC2086
        install_packages $BLENDER_NEEDS
    fi
fi
blender_says="$("$BLENDER" --version | head -1)"
echo "   $blender_says"
found="$(echo "$blender_says" | sed -nE 's/^Blender ([0-9]+\.[0-9]+).*/\1/p')"
if [ -z "$found" ] || [ "$(printf '%s\n%s\n' "$BLENDER_AT_LEAST" "$found" | sort -V | head -1)" != "$BLENDER_AT_LEAST" ]; then
    echo "   Rendering needs Blender $BLENDER_AT_LEAST or newer. Leave ROBOT_BLENDER unset to download $BLENDER_VERSION."
    exit 1
fi

echo "== ffmpeg, for replay videos, and the DejaVu fonts, for tables and maps"
missing=()
command -v ffmpeg >/dev/null || missing+=(ffmpeg)
[ -f /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf ] || missing+=(fonts-dejavu-core)
[ ${#missing[@]} -eq 0 ] || install_packages "${missing[@]}"

echo "== Python environment"
if [ ! -x "$ROBOT_HOME/venv/bin/python" ]; then
    "$PYTHON" -m venv "$ROBOT_HOME/venv"
fi
"$ROBOT_HOME/venv/bin/pip" install --quiet -r "$REPO/requirements.txt"

echo "== Assets (ASSETS.md lists their sources and licences)"
"$ROBOT_HOME/venv/bin/python" "$REPO/src/fetch_assets.py"

echo "== What is built once from the assets (the people, then their motions), into $ROBOT_HOME/built"
mkdir -p "$ROBOT_HOME/built"
# The scripts run in name order (the people before their motions); plain byte order, whatever the locale.
export LC_COLLATE=C
for script in "$REPO"/in_blender/build_*.py; do
    echo "   $(basename "$script")"
    log="$ROBOT_HOME/built/$(basename "$script" .py).log"
    # Without --python-exit-code Blender reports success even when the script has raised.
    "$BLENDER" --background --factory-startup --disable-autoexec --python-exit-code 1 --python "$script" > "$log" 2>&1 \
        || { echo "   failed, see $log"; exit 1; }
done

echo "== Where Cycles can render (in_blender/render_settings.py)"
log="$ROBOT_HOME/built/list_devices.log"
"$BLENDER" --background --factory-startup --disable-autoexec --python-exit-code 1 \
    --python "$REPO/in_blender/list_devices.py" > "$log" 2>&1 || { echo "   failed, see $log"; exit 1; }
sed -n '/^Cycles devices/,/^   AUTO/p' "$log"
echo "Done. Run things with $ROBOT_HOME/venv/bin/python"
