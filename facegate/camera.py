"""Select the native camera for the current platform."""

import sys


def create_camera():
    if sys.platform == "darwin":
        from .macos import Camera
    elif sys.platform == "win32":
        from .windows import Camera
    else:
        raise RuntimeError("FaceGate поддерживает macOS и Windows.")
    return Camera()
