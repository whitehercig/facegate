"""Validate the exact model versions used by FaceGate."""

import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HASHES = {
    "Widerface-RetinaFace.caffemodel": "d08338a2c207df16a9c566f767fea67fb43ba6fff76ce11e938fe3fabefb9402",
    "deploy.prototxt": "9fe2f141b4baee039ed9442da2833e216af40a6ff3e639e7b39258812bcda808",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "minifas_v1se.onnx": "2b0ac383d35a87ab3ebe23b6f5b2b71b9c74abec498e3b6a165152e296caebfa",
    "minifas_v2.onnx": "f2542dc3a1c644c0d4d5123449f617253bbbc640e4d3f398877cd3efb11708c0",
    "sface.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
}
LANDMARK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def matched(path, expected):
    if not path.is_file():
        return False
    digest = sha256()
    with path.open("rb") as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def verify(directory):
    for name, expected in HASHES.items():
        if not matched(directory / name, expected):
            raise RuntimeError(f"Не удалось подтвердить целостность модели {name}.")


def prepare(directory):
    path = directory / "face_landmarker.task"
    expected = HASHES[path.name]
    if not matched(path, expected):
        print("Загрузка MediaPipe Face Landmarker…", flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            candidate = Path(temporary.name)
            try:
                with urlopen(LANDMARK_URL, timeout=30) as remote:
                    shutil.copyfileobj(remote, temporary)
                temporary.flush()
                if not matched(candidate, expected):
                    raise RuntimeError("Контрольная сумма модели MediaPipe не совпала.")
                candidate.replace(path)
            finally:
                candidate.unlink(missing_ok=True)
    verify(directory)


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent.parent / "models")
