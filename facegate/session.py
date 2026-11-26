"""Fail-closed identification and enrollment for one camera attempt."""

from collections import deque
from dataclasses import dataclass
from secrets import SystemRandom
from typing import Optional, Sequence

import numpy as np

from .store import Profile

MATCH_THRESHOLD = 0.48
MATCH_MARGIN = 0.06
DUPLICATE_THRESHOLD = 0.62
TRACK_THRESHOLD = 0.40
MOVING_ANCHOR_THRESHOLD = 0.20
ADJACENT_FACE_THRESHOLD = 0.65
PAD_THRESHOLD = 0.70
SAMPLE_COUNT = 5
ATTEMPT_SECONDS = 65
VERIFICATION_WINDOW = 13
ACTION_WINDOW = 12
LOGIN_ACTION_COUNT = 2
ENROLLMENT_ACTION_COUNT = 3
FRONTAL_YAW_LIMIT = 30
FRONTAL_PITCH_LIMIT = 27
POSE_STABILITY = 9
SECOND_FACE_WINDOW = 0.65
SECOND_FACE_FRAMES = 3
FACE_RECOVERY_SECONDS = 1.5
IDENTITY_RECOVERY_SECONDS = 0.72

FRAME_HINTS = {
    "missing": "Расположите лицо в центре кадра.",
    "dark": "Добавьте свет перед лицом и уберите яркий источник позади.",
    "position": "Верните лицо в центр кадра и немного измените расстояние до камеры.",
    "landmarks": "Посмотрите на объектив и держите лицо целиком в кадре.",
    "frame": "Дождитесь обновления изображения с камеры.",
}


@dataclass(frozen=True)
class Observation:
    issue: str = ""
    box: Optional[tuple] = None
    embedding: Optional[np.ndarray] = None
    yaw: float = 0
    pitch: float = 0
    jaw: float = 0
    pad: Optional[float] = None


@dataclass(frozen=True)
class Feedback:
    title: str
    detail: str = ""
    step: int = 0
    action: str = ""
    outcome: str = ""
    samples: Optional[np.ndarray] = None
    identity: Optional[Profile] = None


ACTIONS = {
    "left": (
        "Поверните голову влево",
        "Слегка поверните голову к левому краю кадра и задержитесь.",
    ),
    "right": (
        "Поверните голову вправо",
        "Слегка поверните голову к правому краю кадра и задержитесь.",
    ),
    "nod": ("Слегка опустите подбородок", "Наклоните голову вниз и ненадолго задержитесь."),
    "mouth": ("Откройте рот", "Откройте рот и задержитесь до следующей подсказки."),
}
HEAD_ACTIONS = ("left", "right", "nod")

POSITION = Feedback("Посмотрите прямо", "Расположите лицо в центре и равномерно осветите его.")


class Attempt:
    def __init__(self, started: float, profiles: Sequence[Profile], *, enrolling=False):
        self.deadline = started + ATTEMPT_SECONDS
        self.profiles = tuple(profiles)
        self.gallery = (
            np.stack([profile.embeddings.T for profile in profiles]) if profiles else None
        )
        self.enrolling = enrolling
        self.identity = None
        random = SystemRandom()
        action_count = ENROLLMENT_ACTION_COUNT if enrolling else LOGIN_ACTION_COUNT
        self.actions = ["mouth", *random.sample(HEAD_ACTIONS, action_count - 1)]
        random.shuffle(self.actions)
        self.stage = "baseline"
        self.step = 0
        self.phase = "ready"
        self.step_deadline = started + VERIFICATION_WINDOW
        self.prompt_at = started
        self.last_frame = started
        self.unusable_since = None
        self.identity_lost_since = None
        self.extra_face_times = deque(maxlen=SECOND_FACE_FRAMES)
        self.held_since = None
        self.last_sample = float("-inf")
        self.samples = []
        self.pads = []
        self.anchor = None
        self.initial_samples = None
        self.neutral_pose = None
        self.neutral_jaw = 0.0
        self.poses = []
        self.jaws = []
        self.passive_feedback = None
        self.last_frame_issue = ""
        self.previous_face = None
        self.result = None

    def deny(self, detail: str) -> Feedback:
        title = "Регистрация прервана" if self.enrolling else "Доступ закрыт"
        self.result = Feedback(title, detail, outcome="denied")
        return self.result

    def check_time(self, now: float) -> Optional[Feedback]:
        if self.result:
            return self.result
        if now >= self.deadline or now >= self.step_deadline:
            if self.stage == "challenge":
                return self.deny(
                    f"Не успели выполнить команду «{ACTIONS[self.actions[self.step]][0]}»."
                )
            if self.passive_feedback:
                return self.deny(self.passive_feedback.detail)
            if self.last_frame_issue in FRAME_HINTS:
                return self.deny(
                    f"Не удалось собрать чёткие кадры. {FRAME_HINTS[self.last_frame_issue]}"
                )
            return self.deny(
                "Не удалось собрать достаточно чётких кадров. Посмотрите прямо на камеру."
            )
        if now - self.last_frame > 3.5:
            return self.deny("Камера перестала передавать кадры. Проверьте разрешение и повторите.")
        return None

    def observe(self, frame: Observation, captured: float, now: float) -> Feedback:
        ended = self.check_time(now)
        if ended:
            return ended
        if captured <= self.last_frame or now - captured > 0.75:
            return self.prompt()
        gap = captured - self.last_frame
        self.last_frame = captured
        if gap > 0.32:
            self.held_since = None
            if gap > 0.85 and self.anchor is not None:
                return self.deny("Поток камеры прервался. Повторите проверку.")
        if frame.issue == "multiple":
            self.extra_face_times.append(captured)
            if (
                len(self.extra_face_times) == SECOND_FACE_FRAMES
                and captured - self.extra_face_times[0] <= SECOND_FACE_WINDOW
            ):
                return self.deny(
                    "Камера видит второе лицо или изображение лица. Оставьте в кадре одного человека."
                )
        if frame.issue or frame.embedding is None:
            return self.unusable(captured, frame.issue or "missing")
        if self.anchor is not None:
            anchor_score = float(self.anchor @ frame.embedding)
            profile_score = (
                float(np.max(self.identity.embeddings @ frame.embedding)) if self.identity else 1.0
            )
            if min(anchor_score, profile_score) < TRACK_THRESHOLD and not self.same_face_in_motion(
                frame, captured, min(anchor_score, profile_score)
            ):
                return self.unusable(captured, "changed")
        self.previous_face = (captured, frame)
        self.unusable_since = None
        self.identity_lost_since = None
        self.last_frame_issue = ""

        if self.stage == "challenge":
            return self.challenge(frame, captured, now)
        return self.sample_neutral(frame, captured, now)

    def unusable(self, captured: float, issue: str) -> Feedback:
        self.last_frame_issue = issue
        self.held_since = None
        if self.unusable_since is None:
            self.unusable_since = captured
        interruption = captured - self.unusable_since
        different = issue == "changed"
        contested = issue == "multiple" or different
        if contested or interruption >= 0.45:
            self.previous_face = None
            if self.stage == "challenge":
                self.phase = "ready"
            else:
                self.clear_samples()

        if different:
            if self.identity_lost_since is None:
                self.identity_lost_since = captured
            if captured - self.identity_lost_since >= IDENTITY_RECOVERY_SECONDS:
                return self.deny(
                    "Не удалось подтвердить, что в кадре тот же человек. Начните заново."
                )

        if issue == "multiple":
            return Feedback("Проверяем кадр", "В кадре должно быть видно одно лицо.", self.step)
        if different:
            return Feedback("Выравниваем лицо", "Снова посмотрите прямо в камеру.", self.step)

        hint = FRAME_HINTS.get(issue, FRAME_HINTS["missing"])
        if self.anchor is not None and interruption >= FACE_RECOVERY_SECONDS:
            return self.deny(f"Камера не смогла продолжить проверку. {hint}")
        return Feedback("Удерживайте лицо в кадре", hint, self.step)

    def same_face_in_motion(self, frame: Observation, captured: float, score: float) -> bool:
        # Recheck against the original face whenever the user faces the camera.
        # During the action, also allow a continuous sequence of the same face as its pose changes.
        if (
            self.stage != "challenge"
            or self.phase == "ready"
            or score < MOVING_ANCHOR_THRESHOLD
            or self.previous_face is None
            or frame.box is None
        ):
            return False
        if self.neutral(frame) and (
            self.actions[self.step] != "mouth" or frame.jaw <= self.neutral_jaw + 0.17
        ):
            return False
        previous_at, previous = self.previous_face
        if (
            captured - previous_at > 0.32
            or previous.box is None
            or abs(previous.yaw - frame.yaw) > 16
            or abs(previous.pitch - frame.pitch) > 16
        ):
            return False
        x, y, width, height = frame.box
        old_x, old_y, old_width, old_height = previous.box
        return (
            abs(x + width / 2 - old_x - old_width / 2) <= 0.25 * old_width
            and abs(y + height / 2 - old_y - old_height / 2) <= 0.25 * old_height
            and 0.67 * old_width <= width <= 1.50 * old_width
            and 0.67 * old_height <= height <= 1.50 * old_height
            and float(previous.embedding @ frame.embedding) >= ADJACENT_FACE_THRESHOLD
        )

    def match_batch(self, embeddings: np.ndarray) -> str:
        if self.gallery is None:
            return "" if self.enrolling else "Нет зарегистрированных профилей."

        scores = np.max(embeddings @ self.gallery, axis=2)
        medians = np.median(scores, axis=1)
        ranking = np.argsort(-medians)
        best = ranking[0]
        if self.enrolling:
            if medians[best] >= DUPLICATE_THRESHOLD:
                return "Это лицо уже совпадает с существующим профилем."
            return ""
        if medians[best] < MATCH_THRESHOLD or min(scores[best]) < TRACK_THRESHOLD:
            return "Лицо не совпало ни с одним зарегистрированным профилем."
        if len(ranking) > 1 and medians[best] - medians[ranking[1]] < MATCH_MARGIN:
            return "Лицо совпало сразу с несколькими профилями. Повторите проверку."
        candidate = self.profiles[best]
        if self.identity is not None and candidate.id != self.identity.id:
            return "В ходе проверки изменилось распознанное лицо. Начните заново."
        self.identity = candidate
        return ""

    def clear_samples(self):
        self.samples.clear()
        self.pads.clear()
        self.poses.clear()
        self.jaws.clear()
        self.last_sample = float("-inf")

    def neutral(self, frame: Observation) -> bool:
        if self.neutral_pose is None:
            return abs(frame.yaw) <= FRONTAL_YAW_LIMIT and abs(frame.pitch) <= FRONTAL_PITCH_LIMIT
        yaw, pitch = self.neutral_pose
        return abs(frame.yaw - yaw) <= POSE_STABILITY and abs(frame.pitch - pitch) <= POSE_STABILITY

    def sample_neutral(self, frame: Observation, captured: float, now: float) -> Feedback:
        if not self.neutral(frame):
            self.clear_samples()
            return self.prompt()
        if self.samples and float(self.samples[0] @ frame.embedding) < TRACK_THRESHOLD:
            self.clear_samples()
        pose = (frame.yaw, frame.pitch)
        if (
            self.poses
            and max(abs(angle - start) for angle, start in zip(pose, self.poses[0]))
            > POSE_STABILITY
        ):
            self.clear_samples()
        if frame.pad is None:
            self.passive_feedback = Feedback(
                "Уточняем изображение",
                "Камера не смогла оценить живость. Посмотрите на объектив при ровном свете.",
                self.step,
            )
            return self.passive_feedback
        if captured - self.last_sample < 0.14:
            return self.passive_feedback or self.prompt()
        self.last_sample = captured
        self.samples.append(frame.embedding)
        self.pads.append(frame.pad)
        self.poses.append(pose)
        self.jaws.append(frame.jaw)
        if len(self.samples) < SAMPLE_COUNT:
            return self.passive_feedback or self.prompt()

        embeddings = np.stack(self.samples)
        if float(np.median(self.pads)) < PAD_THRESHOLD:
            self.clear_samples()
            self.passive_feedback = Feedback(
                "Проверяем живость",
                "Модель пока не подтвердила живость. Добавьте свет перед лицом и посмотрите прямо.",
                self.step,
            )
            return self.passive_feedback
        mismatch = self.match_batch(embeddings)
        if mismatch:
            return self.deny(mismatch)

        if self.stage == "baseline":
            self.initial_samples = embeddings
            center = embeddings.mean(axis=0)
            self.anchor = center / np.linalg.norm(center)
            self.neutral_pose = tuple(np.median(self.poses, axis=0))
            self.neutral_jaw = float(np.median(self.jaws))
            self.stage = "challenge"
            self.prepare_step(now)
            return self.prompt()

        self.result = Feedback(
            "Профиль сохранён" if self.enrolling else "Доступ открыт",
            step=len(self.actions),
            outcome="enrolled" if self.enrolling else "verified",
            samples=np.concatenate((self.initial_samples, embeddings)) if self.enrolling else None,
            identity=self.identity,
        )
        return self.result

    def prepare_step(self, now: float):
        self.clear_samples()
        self.passive_feedback = None
        self.phase = "ready"
        self.held_since = None
        self.prompt_at = now + SystemRandom().uniform(0.25, 0.50)
        self.step_deadline = now + (VERIFICATION_WINDOW if self.stage == "final" else ACTION_WINDOW)

    def challenge(self, frame: Observation, captured: float, now: float) -> Feedback:
        if captured < self.prompt_at:
            return self.prompt()
        relaxed_jaw = frame.jaw <= self.neutral_jaw + 0.17
        if self.phase == "ready":
            if self.holds(self.neutral(frame) and relaxed_jaw, captured, 0.16):
                self.phase = "move"
                self.prompt_at = now
                self.held_since = None
            return self.prompt()

        if self.phase == "move":
            action = self.actions[self.step]
            neutral_yaw, neutral_pitch = self.neutral_pose
            yaw, pitch = frame.yaw - neutral_yaw, frame.pitch - neutral_pitch
            target = {
                "left": -38 <= yaw <= -13 and abs(pitch) <= 19 and relaxed_jaw,
                "right": 13 <= yaw <= 38 and abs(pitch) <= 19 and relaxed_jaw,
                "nod": -36 <= pitch <= -11 and abs(yaw) <= 16 and relaxed_jaw,
                "mouth": frame.jaw >= max(0.42, self.neutral_jaw + 0.26)
                and abs(yaw) <= 14
                and abs(pitch) <= 15,
            }[action]
            if self.holds(target, captured, 0.15):
                self.phase = "return"
                self.prompt_at = now
                self.held_since = None
            return self.prompt()

        if self.holds(self.neutral(frame) and relaxed_jaw, captured, 0.18):
            self.step += 1
            if self.step == len(self.actions):
                self.stage = "final"
            self.prepare_step(now)
        return self.prompt()

    def holds(self, condition: bool, captured: float, duration: float) -> bool:
        if not condition:
            self.held_since = None
            return False
        if self.held_since is None:
            self.held_since = captured
        return captured - self.held_since >= duration

    def prompt(self) -> Feedback:
        if self.stage == "baseline":
            return POSITION
        if self.stage == "final":
            return Feedback("Посмотрите прямо", "Завершаем проверку лица.", step=len(self.actions))
        if self.phase == "return":
            if self.actions[self.step] == "mouth":
                return Feedback("Закройте рот", "Смотрите прямо в камеру.", self.step)
            return Feedback("Вернитесь прямо", "Снова посмотрите в камеру.", self.step)
        if self.phase == "ready":
            return Feedback(
                "Смотрите прямо", "Следующая команда появится автоматически.", self.step
            )
        title, detail = ACTIONS[self.actions[self.step]]
        return Feedback(title, detail, self.step, self.actions[self.step])
