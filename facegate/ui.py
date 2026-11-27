"""Native interface and the camera-to-access controller."""

import logging
import sqlite3
from math import ceil
from time import monotonic

from PySide6.QtCore import QObject, QRectF, Qt, QThread, QTimer, Signal, Slot, qInfo
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .profiles import ProfilesDialog, enter_name
from .session import ENROLLMENT_ACTION_COUNT, LOGIN_ACTION_COUNT, Attempt, Feedback
from .vision import Vision

LEASE_SECONDS = 45

STYLES = """
QMainWindow, QWidget#root { background: #101619; color: #eff6f4; }
QLabel { color: #eff6f4; }
QLabel#muted { color: #a0b4b0; }
QLabel#accent { color: #80e7c1; }
QFrame#panel { background: #192326; border: 1px solid #304140; border-radius: 18px; }
QFrame#vault { background: #122821; border: 1px solid #3b695b; border-radius: 18px; }
QDialog#profiles { background: #192326; color: #eff6f4; }
QDialog#profiles QLineEdit, QDialog#profiles QListWidget {
    background: #101619; color: #eff6f4; border: 1px solid #435752; border-radius: 8px;
    padding: 9px; font-size: 15px; selection-background-color: #367561; selection-color: #fff;
}
QDialog#profiles QListWidget::item { padding: 8px; }
QDialog#profiles QLineEdit:focus { border: 1px solid #9af0ce; }
QPushButton {
    background: #9af0ce; color: #132a22; border: 0; border-radius: 10px;
    padding: 13px 16px; font-size: 15px; font-weight: 700;
}
QPushButton:hover { background: #c0ffe7; }
QPushButton:pressed { background: #68c8a5; }
QPushButton:disabled { background: #303d3d; color: #a1aeab; }
QPushButton:focus { border: 2px solid #ffffff; padding: 11px 14px; }
QPushButton#secondary { background: #243331; color: #e5f6ef; }
QPushButton#secondary:hover { background: #344a45; }
QPushButton#secondary:disabled { background: #27302f; color: #a1aeab; }
QProgressBar { background: #2b3a38; border: 0; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #80e7c1; border-radius: 3px; }
"""


def label(text, size=14, weight=QFont.Weight.Normal, color=""):
    widget = QLabel(text)
    widget.setFont(QFont("Helvetica Neue", size, weight))
    if color:
        widget.setObjectName(color)
    widget.setWordWrap(True)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.box = None
        self.activity = False
        self.action = ""
        self.setMinimumSize(420, 350)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def display(self, bgr):
        height, width = bgr.shape[:2]
        self.image = QImage(
            bgr.data, width, height, width * 3, QImage.Format.Format_BGR888
        ).mirrored(True, False)
        self.update()

    def clear(self):
        self.image = QImage()
        self.box = None
        self.activity = False
        self.action = ""
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        bounds = QRectF(self.rect())
        painter.fillRect(bounds, QColor("#090f12"))
        if self.image.isNull():
            grid = QPen(QColor("#172325"), 1)
            painter.setPen(grid)
            for x in range(0, self.width(), 29):
                painter.drawLine(x, 0, x, self.height())
            for y in range(0, self.height(), 29):
                painter.drawLine(0, y, self.width(), y)
        else:
            fit = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            frame = QRectF(
                (self.width() - fit.width()) / 2,
                (self.height() - fit.height()) / 2,
                fit.width(),
                fit.height(),
            )
            painter.drawImage(frame, self.image)
            if self.box:
                x, y, width, height = self.box
                painter.setPen(QPen(QColor("#9af0ce"), 1.7))
                painter.drawRoundedRect(
                    QRectF(
                        frame.x() + (1 - x - width) * frame.width(),
                        frame.y() + y * frame.height(),
                        width * frame.width(),
                        height * frame.height(),
                    ),
                    14,
                    14,
                )
        center = bounds.center()
        oval_height = min(self.height() * 0.62, self.width() * 0.64)
        oval_width = oval_height * 0.72
        if self.image.isNull() or not self.box:
            painter.setPen(QPen(QColor("#4e7c73"), 1.5, Qt.PenStyle.DashLine))
            painter.drawEllipse(
                QRectF(
                    center.x() - oval_width / 2,
                    center.y() - oval_height / 2,
                    oval_width,
                    oval_height,
                )
            )
        if self.image.isNull():
            painter.setPen(QColor("#9fb5b0"))
            painter.setFont(QFont("Helvetica Neue", 15, QFont.Weight.Medium))
            painter.drawText(
                bounds,
                Qt.AlignmentFlag.AlignCenter,
                "Подключаем камеру…" if self.activity else "Камера выключена",
            )
        elif self.action in ("left", "right"):
            painter.setPen(QColor("#b1ffdf"))
            painter.setFont(QFont("Helvetica Neue", 38, QFont.Weight.Bold))
            side = (
                Qt.AlignmentFlag.AlignLeft if self.action == "left" else Qt.AlignmentFlag.AlignRight
            )
            painter.drawText(
                bounds.adjusted(24, 0, -24, 0),
                side | Qt.AlignmentFlag.AlignVCenter,
                "←" if self.action == "left" else "→",
            )
        elif self.action == "nod":
            painter.setPen(QColor("#b1ffdf"))
            painter.setFont(QFont("Helvetica Neue", 38, QFont.Weight.Bold))
            painter.drawText(
                bounds.adjusted(0, 0, 0, -18),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                "↓",
            )


class InferenceWorker(QObject):
    loaded = Signal(str)
    inspected = Signal(int, float, object, str)

    def __init__(self, models):
        super().__init__()
        self.models = models
        self.vision = None

    @Slot()
    def open(self):
        try:
            self.vision = Vision(self.models)
        except Exception:
            logging.exception("Model initialization failed")
            self.loaded.emit("Не удалось загрузить модели. Проверьте установку и запустите снова.")
        else:
            self.loaded.emit("")

    @Slot()
    def reset(self):
        if self.vision:
            self.vision.reset()

    @Slot(int, float, object, bool)
    def inspect(self, generation, at, frame, check_pad):
        try:
            self.inspected.emit(generation, at, self.vision.inspect(frame, check_pad=check_pad), "")
        except Exception:
            logging.exception("Frame inference failed")
            self.inspected.emit(
                generation, at, None, "Не удалось проверить кадр. Повторите попытку."
            )

    @Slot()
    def close(self):
        if self.vision:
            self.vision.close()
            self.vision = None
        QThread.currentThread().quit()


class Window(QMainWindow):
    infer = Signal(int, float, object, bool)
    clear_worker = Signal()
    close_worker = Signal()
    camera_reply = Signal(bool)

    def __init__(self, store, models, camera):
        super().__init__()
        self.setWindowTitle("FaceGate")
        self.setMinimumSize(840, 600)
        self.resize(1020, 675)
        self.setStyleSheet(STYLES)
        self.store = store
        self.profiles = store.profiles()
        self.enrollment_name = None
        self.camera = camera
        self.attempt = None
        self.generation = 0
        self.busy = False
        self.ready = False
        self.starting = False
        self.lease_until = 0
        self.signed_in_id = None
        self.last_sent = 0
        self._build()
        self.set_idle()
        self.thread = QThread(self)
        self.worker = InferenceWorker(models)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.open)
        self.infer.connect(self.worker.inspect)
        self.clear_worker.connect(self.worker.reset)
        self.close_worker.connect(self.worker.close)
        self.worker.loaded.connect(self.models_loaded)
        self.worker.inspected.connect(self.receive)
        self.camera_reply.connect(self.camera_authorized, Qt.ConnectionType.QueuedConnection)
        self.camera_start = QTimer(self, interval=20, singleShot=True)
        self.camera_start.timeout.connect(self.begin_attempt)
        self.thread.start()
        self.timer = QTimer(self, interval=30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        QApplication.instance().applicationStateChanged.connect(self.activity_changed)

    def _build(self):
        profile = self.menuBar().addMenu("Профили")
        self.manage_action = profile.addAction("Управление профилями…")
        self.manage_action.triggered.connect(self.request_profiles)

        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(29, 25, 29, 23)
        layout.setSpacing(17)

        header = QHBoxLayout()
        brand = label("FaceGate", 26, QFont.Weight.Bold)
        header.addWidget(brand)
        header.addStretch()
        self.mode = label("", 13, QFont.Weight.DemiBold, "accent")
        header.addWidget(self.mode)
        layout.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(16)
        layout.addLayout(content, 1)
        self.stage = QStackedWidget()
        content.addWidget(self.stage, 1)
        self.preview = Preview()
        self.stage.addWidget(self.preview)
        self.vault = QFrame(objectName="vault")
        vault_layout = QVBoxLayout(self.vault)
        vault_layout.setContentsMargins(32, 30, 32, 30)
        vault_layout.setSpacing(12)
        vault_layout.addStretch()
        vault_layout.addWidget(label("✓", 38, QFont.Weight.Bold, "accent"))
        vault_layout.addWidget(label("Защищённый раздел", 28, QFont.Weight.Bold))
        self.vault_user = label("", 15, color="muted")
        self.vault_user.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vault_layout.addWidget(self.vault_user)
        vault_layout.addStretch()
        self.stage.addWidget(self.vault)

        panel = QFrame(objectName="panel")
        panel.setFixedWidth(330)
        content.addWidget(panel)
        info = QVBoxLayout(panel)
        info.setContentsMargins(22, 20, 22, 20)
        info.setSpacing(10)

        self.status = label("ПОДГОТОВКА", 11, QFont.Weight.Bold, "accent")
        info.addWidget(self.status)
        self.title = label("", 24, QFont.Weight.Bold)
        self.title.setMinimumHeight(57)
        info.addWidget(self.title)
        self.detail = label("", 13, color="muted")
        self.detail.setMinimumHeight(48)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        info.addWidget(self.detail)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 3)
        info.addWidget(self.progress)
        self.steps = []
        for text in ("Лицо в кадре", "Три действия", "Подтверждение"):
            row = label(text, 13, QFont.Weight.Medium, "muted")
            self.steps.append(row)
            info.addWidget(row)

        info.addStretch()
        self.primary = QPushButton("")
        self.primary.clicked.connect(self.start)
        self.primary.setMinimumHeight(46)
        info.addWidget(self.primary)
        self.register_button = QPushButton("Зарегистрировать лицо", objectName="secondary")
        self.register_button.clicked.connect(self.request_enrollment)
        info.addWidget(self.register_button)
        self.secondary = QPushButton("Отмена", objectName="secondary")
        self.secondary.setMinimumHeight(40)
        self.secondary.clicked.connect(self.cancel)
        self.secondary.hide()
        info.addWidget(self.secondary)
        self.manage_button = QPushButton("Профили", objectName="secondary")
        self.manage_button.clicked.connect(self.request_profiles)
        self.manage_button.setMinimumHeight(40)
        info.addWidget(self.manage_button)
        self.footer = label("Локальная обработка  ·  Кадры не сохраняются", 12, color="muted")
        layout.addWidget(self.footer)

    def models_loaded(self, error):
        self.ready = not bool(error)
        if error:
            self.set_feedback(Feedback("Ошибка запуска", error, outcome="denied"))
        else:
            self.set_idle()

    def set_feedback(self, feedback):
        self.title.setText(feedback.title)
        self.detail.setText(feedback.detail)
        self.progress.setValue(feedback.step)
        self.preview.action = feedback.action
        self.preview.update()
        if feedback.outcome == "denied":
            self.status.setText("ПРОВЕРКА ПРЕРВАНА")
            self.status.setStyleSheet("color: #ffb298;")
        elif feedback.outcome in ("verified", "enrolled"):
            self.status.setStyleSheet("")

    def update_steps(self):
        if self.attempt:
            enrolling = self.attempt.enrolling
            current = ("baseline", "challenge", "final").index(self.attempt.stage)
            action_count = len(self.attempt.actions)
        else:
            enrolling = self.enrollment_name is not None or not self.profiles
            current = -1
            action_count = ENROLLMENT_ACTION_COUNT if enrolling else LOGIN_ACTION_COUNT
        names = ("Лицо в кадре", "Три действия" if enrolling else "Два действия", "Подтверждение")
        self.progress.setMaximum(action_count)
        for index, row in enumerate(self.steps):
            prefix = "✓" if 0 <= index < current else "●" if index == current else "○"
            row.setText(f"{prefix}   {names[index]}")
            row.setStyleSheet("color: #a0edcf;" if 0 <= index <= current else "")

    def set_idle(self, feedback=None):
        self.enrollment_name = None
        empty = not self.profiles
        self.stage.setCurrentWidget(self.preview)
        self.manage_action.setEnabled(False)
        self.manage_button.hide()
        self.register_button.setVisible(not empty)
        self.register_button.setEnabled(self.ready)
        self.mode.setText("Регистрация" if empty else "Вход по лицу")
        self.status.setStyleSheet("")
        self.status.setText("НЕТ ПРОФИЛЕЙ" if empty else "ЗАЩИЩЁННЫЙ РАЗДЕЛ ЗАКРЫТ")
        self.primary.setText("Зарегистрировать лицо" if empty else "Начать проверку")
        self.primary.show()
        self.primary.setEnabled(self.ready)
        self.secondary.hide()
        self.update_steps()
        if not feedback:
            feedback = Feedback(
                "Настройте доступ" if empty else "Подтвердите личность",
                "Введите имя и выполните команды перед камерой."
                if empty
                else "Приложение проверит живость и найдёт ваш профиль.",
            )
            if not self.ready:
                feedback = Feedback("Подготовка моделей", "Начать можно после загрузки.")
        self.set_feedback(feedback)

    def start(self):
        if self.lease_until:
            self.lock_access()
            return
        if not self.ready or self.starting or self.attempt:
            return
        if self.enrollment_name is not None:
            self.request_camera()
            return
        if not self.profiles:
            self.request_enrollment()
            return
        if self.store.wait_seconds() > 0:
            return
        self.request_camera()

    def request_camera(self):
        self.starting = True
        self.manage_action.setEnabled(False)
        self.primary.setEnabled(False)
        self.register_button.hide()
        self.secondary.hide()
        self.camera.request_permission(self.camera_reply.emit)

    def request_enrollment(self):
        if not self.ready or self.starting or self.attempt or self.lease_until or self.enrollment_name:
            return
        self.starting = True
        try:
            name = enter_name(self, self.store)
        except (sqlite3.DatabaseError, ValueError):
            self.starting = False
            self.store_error()
            return
        self.enroll_with_name(name)

    def request_profiles(self):
        if not self.ready or self.starting or self.attempt or self.enrollment_name is not None:
            return
        if not self.profiles or self.signed_in_id != self.profiles[0].id or monotonic() >= self.lease_until:
            return
        self.lock_access()
        self.starting = True
        self.manage_action.setEnabled(False)
        self.primary.setEnabled(False)
        try:
            manager = ProfilesDialog(self, self.store)
            manager.exec()
            name = manager.enrollment_name
            manager.deleteLater()
            self.profiles = self.store.profiles()
        except (sqlite3.DatabaseError, ValueError):
            self.starting = False
            self.store_error()
            return
        self.enroll_with_name(name)

    def enroll_with_name(self, name):
        if name:
            self.enrollment_name = name
            self.mode.setText(f"Регистрация · {name}")
            self.request_camera()
        else:
            self.starting = False
            self.set_idle()

    @Slot(bool)
    def camera_authorized(self, allowed):
        if not self.starting:
            return
        self.starting = False
        if not allowed:
            self.show_interruption(
                Feedback("Нет доступа к камере", self.camera.permission_hint, outcome="denied")
            )
            return
        self.preview.activity = True
        self.status.setStyleSheet("")
        if self.enrollment_name:
            self.mode.setText(f"Регистрация · {self.enrollment_name}")
            self.status.setText("РЕГИСТРАЦИЯ ЛИЦА")
        else:
            self.status.setText("ПРОВЕРКА В КАДРЕ")
        self.primary.hide()
        self.manage_button.hide()
        self.secondary.show()
        self.set_feedback(Feedback("Подключаем камеру", "Устройство готовится к проверке."))
        self.starting = True
        self.camera_start.start()

    def begin_attempt(self):
        if not self.starting:
            return
        self.starting = False
        self.clear_worker.emit()
        self.generation += 1
        self.last_sent = 0
        try:
            self.camera.start()
        except RuntimeError as error:
            self.camera.stop()
            self.preview.clear()
            self.show_interruption(Feedback("Камера недоступна", str(error), outcome="denied"))
            return
        self.attempt = Attempt(
            monotonic(), self.profiles, enrolling=self.enrollment_name is not None
        )
        qInfo("FaceGate registration started" if self.attempt.enrolling else "FaceGate login started")
        self.update_steps()
        self.set_feedback(self.attempt.prompt())

    def tick(self):
        now = monotonic()
        if self.lease_until:
            remaining = ceil(self.lease_until - now)
            if remaining <= 0:
                self.lock_access()
            else:
                self.status.setText(f"СЕССИЯ АКТИВНА · {remaining} С")
            return
        if self.attempt is None:
            if self.ready and not self.starting and self.profiles and self.enrollment_name is None:
                remaining = ceil(self.store.wait_seconds())
                message = f"Повторить через {remaining} с" if remaining else "Начать проверку"
                if self.primary.text() != message:
                    self.primary.setText(message)
                    self.primary.setEnabled(not remaining)
            return
        result = self.attempt.check_time(now)
        if result:
            self.finish(result)
            return
        try:
            frame = self.camera.latest()
        except RuntimeError as error:
            logging.info("Camera stopped: %s", error)
            self.finish(self.attempt.deny(str(error)))
            return
        if frame:
            captured, bgr = frame
            self.preview.display(bgr)
            if not self.busy and now - self.last_sent >= 0.065:
                self.busy = True
                self.last_sent = now
                self.infer.emit(self.generation, captured, bgr, self.attempt.stage != "challenge")

    @Slot(int, float, object, str)
    def receive(self, generation, captured, observation, error):
        self.busy = False
        if self.attempt is None or generation != self.generation:
            return
        if error:
            self.finish(self.attempt.deny(error))
            return
        feedback = self.attempt.observe(observation, captured, monotonic())
        if feedback.outcome:
            self.finish(feedback)
        else:
            self.preview.box = observation.box
            self.update_steps()
            self.set_feedback(feedback)

    def finish(self, result, *, cancelled=False):
        enrollment_name = self.enrollment_name
        stage = self.attempt.stage if self.attempt else "camera"
        if stage == "challenge":
            stage = f"challenge.{self.attempt.actions[self.attempt.step]}.{self.attempt.phase}"
        self.attempt = None
        self.camera.stop()
        self.preview.clear()
        if result.outcome == "denied":
            qInfo(f"FaceGate verification stopped at {stage}. {result.detail}")
        try:
            if (
                result.outcome == "verified"
                and result.identity is not None
                and enrollment_name is None
            ):
                self.store.clear_failures()
                qInfo("FaceGate login confirmed")
                self.unlock_access(result)
                return
            if result.outcome == "enrolled" and enrollment_name is not None:
                self.store.enroll(enrollment_name, result.samples)
                self.profiles = self.store.profiles()
                qInfo("FaceGate registration saved")
                self.set_idle(
                    Feedback("Профиль сохранён", f"«{enrollment_name}» может войти по лицу.")
                )
                return
            if enrollment_name is None:
                self.store.failed()
        except (sqlite3.DatabaseError, ValueError):
            self.store_error()
            return
        if cancelled:
            self.set_idle(result)
        else:
            self.show_interruption(result)

    def show_interruption(self, feedback):
        if self.enrollment_name is None:
            self.set_idle(feedback)
            return
        self.stage.setCurrentWidget(self.preview)
        self.mode.setText(f"Регистрация · {self.enrollment_name}")
        self.primary.setText("Повторить регистрацию")
        self.primary.setEnabled(self.ready)
        self.primary.show()
        self.secondary.show()
        self.update_steps()
        self.set_feedback(feedback)

    def store_error(self):
        logging.exception("Profile storage failed")
        self.ready = False
        self.set_idle(
            Feedback(
                "Ошибка хранилища", "Доступ закрыт. Перезапустите приложение.", outcome="denied"
            )
        )

    def unlock_access(self, result):
        self.lease_until = monotonic() + LEASE_SECONDS
        self.signed_in_id = result.identity.id
        self.stage.setCurrentWidget(self.vault)
        self.mode.setText("Защищённый раздел")
        self.vault_user.setText(f"Вход подтверждён для пользователя «{result.identity.name}».")
        self.status.setText(f"СЕССИЯ АКТИВНА · {LEASE_SECONDS} С")
        self.set_feedback(
            Feedback(
                result.title, "Сессия закроется автоматически.", result.step, outcome=result.outcome
            )
        )
        for row, text in zip(self.steps, ("Лицо совпало", "Живость подтверждена", "Сессия выдана")):
            row.setText(f"✓   {text}")
            row.setStyleSheet("color: #a0edcf;")
        self.primary.setText("Заблокировать")
        self.primary.setEnabled(True)
        self.primary.show()
        self.secondary.hide()
        manages_profiles = self.signed_in_id == self.profiles[0].id
        self.manage_action.setEnabled(manages_profiles)
        self.manage_button.setVisible(manages_profiles)

    def lock_access(self):
        self.lease_until = 0
        self.signed_in_id = None
        self.vault_user.clear()
        self.set_idle()

    def cancel(self):
        self.starting = False
        self.camera_start.stop()
        if self.attempt:
            self.finish(self.attempt.deny("Проверка отменена."), cancelled=True)
        else:
            self.preview.clear()
            self.set_idle()

    def activity_changed(self, state):
        if state != Qt.ApplicationState.ApplicationActive:
            if self.lease_until:
                self.lock_access()
            elif self.attempt:
                self.finish(self.attempt.deny("Приложение потеряло фокус. Повторите попытку."))

    def closeEvent(self, event):
        self.timer.stop()
        self.starting = False
        self.camera_start.stop()
        if self.attempt:
            self.cancel()
        self.camera.stop()
        self.close_worker.emit()
        self.thread.wait()
        event.accept()
