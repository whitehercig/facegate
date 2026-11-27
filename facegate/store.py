"""Local profiles and restart-safe rate limiting."""

import errno
import os
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROFILE_SHAPE = (10, 128)
MAX_NAME_LENGTH = 40


def lock_instance(handle):
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


@dataclass(frozen=True, eq=False)
class Profile:
    id: int
    name: str
    embeddings: np.ndarray


def normalize_name(name):
    name = " ".join(unicodedata.normalize("NFKC", name).split())
    if not 1 <= len(name) <= MAX_NAME_LENGTH or any(
        unicodedata.category(character).startswith("C") for character in name
    ):
        raise ValueError("Введите имя длиной от 1 до 40 символов без управляющих знаков.")
    return name


def decode_embeddings(version, blob):
    if version != 1 or len(blob) != np.prod(PROFILE_SHAPE) * 4:
        raise ValueError("Сохранённый профиль повреждён или несовместим.")
    data = np.frombuffer(blob, dtype="<f4").reshape(PROFILE_SHAPE)
    if not np.allclose(np.linalg.norm(data, axis=1), 1, atol=0.001):
        raise ValueError("Сохранённый профиль повреждён.")
    return data


class ProfileStore:
    def __init__(self, directory: Path):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = os.fdopen(
            os.open(directory / "instance.lock", os.O_CREAT | os.O_RDWR, 0o600), "r+"
        )
        try:
            lock_instance(self.lock)
        except OSError as error:
            self.lock.close()
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError("FaceGate уже открыт.") from error
            raise
        try:
            self.database = sqlite3.connect(directory / "profile.sqlite3")
            try:
                self.database.execute("PRAGMA secure_delete = ON")
                self.migrate()
            except Exception:
                self.database.close()
                raise
        except Exception:
            self.lock.close()
            raise

    def migrate(self):
        with self.database:
            self.database.execute("BEGIN IMMEDIATE")
            self.database.execute(
                "CREATE TABLE IF NOT EXISTS profiles (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT NOT NULL, name_key TEXT UNIQUE NOT NULL, version INTEGER NOT NULL, "
                "embeddings BLOB NOT NULL)"
            )
            self.database.execute(
                "CREATE TABLE IF NOT EXISTS limiter (id INTEGER PRIMARY KEY CHECK (id = 1), "
                "failures INTEGER NOT NULL, until REAL NOT NULL)"
            )
            legacy_table = self.database.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'owner'"
            ).fetchone()
            if legacy_table:
                legacy = self.database.execute(
                    "SELECT version, embeddings FROM owner WHERE id = 1"
                ).fetchone()
                if legacy:
                    decode_embeddings(*legacy)
                    name = "Владелец"
                    self.database.execute(
                        "INSERT INTO profiles (name, name_key, version, embeddings) VALUES (?, ?, ?, ?)",
                        (name, name.casefold(), *legacy),
                    )
                self.database.execute("DROP TABLE owner")

    def profiles(self):
        return [
            Profile(identifier, name, decode_embeddings(version, blob))
            for identifier, name, version, blob in self.database.execute(
                "SELECT id, name, version, embeddings FROM profiles ORDER BY id"
            )
        ]

    def check_name(self, name, exclude=None):
        name = normalize_name(name)
        row = self.database.execute(
            "SELECT id FROM profiles WHERE name_key = ?", (name.casefold(),)
        ).fetchone()
        if row and row[0] != exclude:
            raise ValueError("Профиль с таким именем уже есть. Укажите другое имя.")
        return name

    def enroll(self, name, samples):
        name = self.check_name(name)
        data = np.asarray(samples, dtype="<f4")
        if data.shape != PROFILE_SHAPE or not np.allclose(
            np.linalg.norm(data, axis=1), 1, atol=0.001
        ):
            raise ValueError("Не удалось подготовить профиль.")
        with self.database:
            self.database.execute(
                "INSERT INTO profiles (name, name_key, version, embeddings) VALUES (?, ?, 1, ?)",
                (name, name.casefold(), data.tobytes()),
            )

    def rename(self, identifier, name):
        name = self.check_name(name, exclude=identifier)
        with self.database:
            self.database.execute(
                "UPDATE profiles SET name = ?, name_key = ? WHERE id = ?",
                (name, name.casefold(), identifier),
            )

    def wait_seconds(self):
        row = self.database.execute("SELECT until FROM limiter WHERE id = 1").fetchone()
        return max(0.0, row[0] - time.time()) if row else 0.0

    def failed(self):
        with self.database:
            row = self.database.execute("SELECT failures FROM limiter WHERE id = 1").fetchone()
            failures = (row[0] if row else 0) + 1
            cooldown = time.time() + 25 if failures >= 3 else 0
            self.database.execute(
                "INSERT OR REPLACE INTO limiter VALUES (1, ?, ?)",
                (0 if cooldown else failures, cooldown),
            )

    def clear_failures(self):
        with self.database:
            self.database.execute("DELETE FROM limiter")

    def erase(self, identifier):
        with self.database:
            self.database.execute("DELETE FROM profiles WHERE id = ?", (identifier,))
