"""Build a local macOS app bundle with a camera purpose string."""

import hashlib
import json
import plistlib
import subprocess
import sys
import sysconfig
from pathlib import Path


def libpython():
    name = sysconfig.get_config_var("PYTHONFRAMEWORK")
    base = Path(sys.base_prefix)
    path = (
        base / name
        if name
        else Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")
    )
    if not path.is_file():
        raise RuntimeError(f"Не удалось найти библиотеку Python: {path}")
    return path


def build(project):
    bundle = project / "FaceGate.app"
    contents = bundle / "Contents"
    executable = contents / "MacOS" / "FaceGate"
    source = project / "macos" / "launcher.c"
    library = libpython()
    plist = plistlib.dumps(
        {
            "CFBundleName": "FaceGate",
            "CFBundleDisplayName": "FaceGate",
            "CFBundleIdentifier": "local.facegate.desktop",
            "CFBundleVersion": "1",
            "CFBundleShortVersionString": "1.0",
            "CFBundlePackageType": "APPL",
            "CFBundleExecutable": "FaceGate",
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "NSCameraUsageDescription": "FaceGate использует камеру для проверки лица и живости.",
        }
    )
    build_key = hashlib.sha256(
        source.read_bytes() + plist + json.dumps(str(library)).encode()
    ).hexdigest()
    stamp = project / ".venv" / "facegate-build"
    if stamp.is_file() and executable.is_file() and stamp.read_text() == build_key:
        return
    print("Сборка FaceGate.app…", flush=True)
    executable.parent.mkdir(parents=True, exist_ok=True)
    (contents / "Info.plist").write_bytes(plist)
    subprocess.run(
        [
            "/usr/bin/clang",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            f'-DFACEGATE_LIBPYTHON="{library}"',
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(bundle)], check=True)
    stamp.write_text(build_key)


if __name__ == "__main__":
    build(Path(__file__).resolve().parent.parent)
