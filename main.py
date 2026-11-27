"""FaceGate desktop entry point."""

import logging
import os
import sqlite3
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QMessageBox

from facegate.camera import create_camera
from facegate.store import ProfileStore
from facegate.ui import Window


def main():
    os.umask(0o077)
    logging.basicConfig(level=logging.WARNING)
    app = QApplication([])
    app.setApplicationName("FaceGate")
    app.setQuitOnLastWindowClosed(True)
    try:
        camera = create_camera()
        directory = Path(
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        )
        store = ProfileStore(directory)
        window = Window(store, Path(__file__).resolve().parent / "models", camera)
        window.show()
    except (RuntimeError, ValueError, OSError, sqlite3.DatabaseError) as error:
        QMessageBox.critical(None, "FaceGate", str(error))
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
