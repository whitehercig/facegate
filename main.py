"""FaceGate desktop entry point."""

import logging
import os
import sqlite3
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox

from facegate.store import ProfileStore
from facegate.ui import Window


def main():
    os.umask(0o077)
    logging.basicConfig(level=logging.WARNING)
    app = QApplication([])
    app.setApplicationName("FaceGate")
    app.setQuitOnLastWindowClosed(True)
    directory = Path.home() / "Library" / "Application Support" / "FaceGate"
    try:
        store = ProfileStore(directory)
        window = Window(store, Path(__file__).resolve().parent / "models")
        window.show()
    except (RuntimeError, ValueError, OSError, sqlite3.DatabaseError) as error:
        QMessageBox.critical(None, "FaceGate", str(error))
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
