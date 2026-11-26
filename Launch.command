#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
umask 077

failure() {
    status=$?
    printf '\nFaceGate завершился с ошибкой (%s). Подробности выше.\n' "$status"
    if [[ -t 0 ]]; then
        read -r -p "Нажмите Enter, чтобы закрыть окно. " || true
    fi
}
trap failure ERR

if [[ "$(uname -s)" != "Darwin" ]]; then
    printf 'Эта сборка FaceGate предназначена для macOS.\n'
    exit 1
fi

if [[ ! -x ".venv/bin/python" ]] || ! cmp -s requirements.txt .venv/installed-requirements.txt; then
    printf 'Установка зависимостей FaceGate…\n'
    python="${FACEGATE_PYTHON:-/usr/bin/python3}"
    "$python" -c 'import sys; assert (3, 9) <= sys.version_info[:2] <= (3, 12), "FaceGate requires Python 3.9–3.12"'
    "$python" -m venv .venv
    .venv/bin/python -m pip install --only-binary=:all: --disable-pip-version-check -r requirements.txt
    cp requirements.txt .venv/installed-requirements.txt
fi

export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/.venv/matplotlib"
.venv/bin/python -m facegate.assets
.venv/bin/python macos/build.py
/usr/bin/open FaceGate.app
