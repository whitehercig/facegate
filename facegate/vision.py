"""Image inference. The camera preview is mirrored independently of inference."""

from math import atan2, degrees, hypot, sqrt
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .assets import verify
from .session import FRONTAL_PITCH_LIMIT, FRONTAL_YAW_LIMIT, Observation

MIN_SECOND_FACE_SIZE = 44
SECOND_FACE_CONFIDENCE = 0.82


def same_region(first, second):
    """Overlap relative to the smaller box accommodates different detector crops."""
    ax, ay, aw, ah = first[:4]
    bx, by, bw, bh = second[:4]
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    smaller_area = min(aw * ah, bw * bh)
    return smaller_area > 0 and width * height >= 0.55 * smaller_area


def landmark_box(points, width, height):
    x = [point.x * width for point in points]
    y = [point.y * height for point in points]
    return min(x), min(y), max(x) - min(x), max(y) - min(y)


def head_angles(matrix):
    x, y, z = (float(value) for value in matrix[:3, 2])
    return -degrees(atan2(x, z)), degrees(atan2(y, hypot(x, z)))


class Vision:
    def __init__(self, models: Path):
        verify(models)
        cv2.setNumThreads(2)

        # Python's file API handles Unicode paths on Windows.
        def model_bytes(filename):
            return np.frombuffer((models / filename).read_bytes(), dtype=np.uint8)

        self.detector = cv2.FaceDetectorYN.create(
            "onnx", model_bytes("yunet.onnx"), [], (640, 480), 0.70, 0.3, 2500
        )
        self.recognizer = cv2.FaceRecognizerSF.create("onnx", model_bytes("sface.onnx"), [])
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=(models / "face_landmarker.task").read_bytes()
                ),
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                min_face_detection_confidence=0.60,
                min_face_presence_confidence=0.60,
                num_faces=2,
            )
        )
        self.pad_detector = cv2.dnn.readNetFromCaffe(
            model_bytes("deploy.prototxt"), model_bytes("Widerface-RetinaFace.caffemodel")
        )
        self.pad_models = [
            (cv2.dnn.readNetFromONNX(model_bytes(filename)), scale)
            for filename, scale in (("minifas_v2.onnx", 2.7), ("minifas_v1se.onnx", 4.0))
        ]
        self.previous_frame = None

    def close(self):
        self.landmarker.close()

    def reset(self):
        self.previous_frame = None

    def inspect(self, bgr: np.ndarray, *, check_pad=True) -> Observation:
        if self.previous_frame is not None and np.array_equal(bgr, self.previous_frame):
            return Observation(issue="frame")
        self.previous_frame = bgr
        height, width = bgr.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(bgr)
        if faces is None:
            return Observation(issue="missing")
        detections = [
            face
            for face in faces
            if np.isfinite(face).all() and min(face[2:4]) >= MIN_SECOND_FACE_SIZE
        ]
        if not detections:
            return Observation(issue="missing")
        detections.sort(key=lambda detection: -detection[14])
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        )
        result = self.landmarker.detect(image)
        boxes = [landmark_box(points, width, height) for points in result.face_landmarks]
        confirmed = [
            (face, [i for i, bounds in enumerate(boxes) if same_region(face, bounds)])
            for face in detections
        ]
        matched_face = next(((face, matches) for face, matches in confirmed if matches), None)
        if matched_face is None:
            return Observation(issue="landmarks")
        face, matched = matched_face
        x, y, w, h = (int(value) for value in face[:4])
        box = (x / width, y / height, w / width, h / height)
        index = min(
            matched,
            key=lambda i: ((result.face_landmarks[i][1].x * width - face[8]) / w) ** 2
            + ((result.face_landmarks[i][1].y * height - face[9]) / h) ** 2,
        )
        extra_yunet = [
            (other, matches) for other, matches in confirmed if not same_region(face, other)
        ]
        extra_meshes = [
            bounds
            for i, bounds in enumerate(boxes)
            if i != index
            and min(bounds[2:]) >= MIN_SECOND_FACE_SIZE
            and not same_region(boxes[index], bounds)
        ]
        if any(any(i not in matched for i in matches) for _, matches in extra_yunet):
            return Observation(issue="multiple", box=box)
        # An isolated detection can be a background artifact. RetinaFace independently
        # checks additional regions before they are treated as a second face.
        extra_boxes = [other[:4] for other, _ in extra_yunet if other[14] >= SECOND_FACE_CONFIDENCE]
        extra_boxes.extend(extra_meshes)
        if any(self.spoof_region(bgr, other) is not None for other in extra_boxes):
            return Observation(issue="multiple", box=box)

        if (
            w < width * 0.11
            or h < height * 0.18
            or h > height * 0.78
            or min(x, y) < 4
            or x + w > width - 4
            or y + h > height - 4
            or abs(x + w / 2 - width / 2) > width * 0.23
            or abs(y + h / 2 - height / 2) > height * 0.24
        ):
            return Observation(issue="position", box=box)
        gray = cv2.cvtColor(bgr[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        if not 44 < gray.mean() < 232 or gray.std() < 15:
            return Observation(issue="dark", box=box)

        if index >= min(len(result.face_blendshapes), len(result.facial_transformation_matrixes)):
            return Observation(issue="landmarks", box=box)
        yaw, pitch = head_angles(result.facial_transformation_matrixes[index])
        jaw = next(
            (
                item.score
                for item in result.face_blendshapes[index]
                if item.category_name == "jawOpen"
            ),
            None,
        )
        if jaw is None or not np.isfinite([yaw, pitch, jaw]).all():
            return Observation(issue="landmarks", box=box)

        embedding = self.embedding(bgr, face)
        pad = None
        if check_pad and abs(yaw) <= FRONTAL_YAW_LIMIT and abs(pitch) <= FRONTAL_PITCH_LIMIT:
            pad = self.live_score(bgr, (x, y, w, h))
        return Observation(box=box, embedding=embedding, yaw=yaw, pitch=pitch, jaw=jaw, pad=pad)

    def embedding(self, bgr, face):
        aligned = self.recognizer.alignCrop(bgr, face)
        vector = self.recognizer.feature(aligned).reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("SFace returned an invalid embedding")
        return vector / norm

    def live_score(self, bgr, face):
        bbox = self.spoof_region(bgr, face)
        if bbox is None:
            return None

        scores = []
        for model, scale in self.pad_models:
            patch = self.patch(bgr, bbox, scale)
            model.setInput(cv2.dnn.blobFromImage(patch))
            logits = model.forward().reshape(-1)
            if not np.isfinite(logits).all():
                return None
            probabilities = np.exp(logits - logits.max())
            scores.append(float(probabilities[1] / probabilities.sum()))
        return float(np.mean(scores))

    def spoof_region(self, bgr, face):
        # Use RetinaFace as in the original MiniFASNet pipeline. A larger detection
        # input helps when the user's face occupies a smaller part of the frame.
        height, width = bgr.shape[:2]
        ratio = width / height
        x, y, w, h = face
        center_x, center_y = x + w / 2, y + h / 2
        dimensions = np.array((width, height, width, height))
        for size in (192, 256):
            small = cv2.resize(bgr, (int(size * sqrt(ratio)), int(size / sqrt(ratio))))
            self.pad_detector.setInput(cv2.dnn.blobFromImage(small, 1, mean=(104, 117, 123)))
            candidates = self.pad_detector.forward("detection_out").reshape(-1, 7)
            for detection in sorted(candidates, key=lambda item: -item[2]):
                if detection[2] < 0.60:
                    break
                if not np.isfinite(detection).all():
                    continue
                left, top, right, bottom = detection[3:] * dimensions
                if left < center_x < right and top < center_y < bottom:
                    bbox = (left, top, right - left + 1, bottom - top + 1)
                    if same_region(face, bbox):
                        return bbox
        return None

    @staticmethod
    def patch(image, bbox, scale):
        height, width = image.shape[:2]
        x, y, w, h = bbox
        scale = min((width - 1) / w, (height - 1) / h, scale)
        patch_w, patch_h = w * scale, h * scale
        left = np.clip(x + (w - patch_w) / 2, 0, width - 1 - patch_w)
        top = np.clip(y + (h - patch_h) / 2, 0, height - 1 - patch_h)
        cropped = image[int(top) : int(top + patch_h) + 1, int(left) : int(left + patch_w) + 1]
        return cv2.resize(cropped, (80, 80))
