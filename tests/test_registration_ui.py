import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from facegate.session import Feedback
from facegate.store import ProfileStore
from facegate.ui import Window


class RegistrationWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ProfileStore(Path(temporary.name))
        self.addCleanup(self.store.lock.close)
        self.addCleanup(self.store.database.close)
        self.camera = Mock(permission_hint="Разрешите доступ к камере.")
        self.camera.request_permission.side_effect = lambda reply: reply(True)
        self.samples = np.eye(128, dtype=np.float32)[:10]

    def open_window(self):
        with patch("facegate.ui.Vision"):
            window = Window(self.store, Path("."), self.camera)
            self.addCleanup(window.close)
            deadline = monotonic() + 5
            while not window.ready and monotonic() < deadline:
                QTest.qWait(10)
        self.assertTrue(window.ready)
        window.timer.stop()
        return window

    def begin(self, window):
        self.app.processEvents()
        window.camera_start.stop()
        window.begin_attempt()

    def test_additional_enrollment_retries_without_reentering_name_or_opening_login(self):
        self.store.enroll("Первый", self.samples)
        window = self.open_window()
        owner = window.profiles[0]
        with patch("facegate.ui.ProfilesDialog") as dialog:
            window.request_profiles()
            dialog.assert_not_called()
            window.unlock_access(Feedback("Готово", identity=owner, outcome="verified"))
            dialog.return_value.enrollment_name = "Новый"
            window.manage_button.click()
            self.begin(window)
            first_attempt = window.attempt
            self.assertTrue(first_attempt.enrolling)
            window.finish(first_attempt.deny("Лицо потеряно"))
            window.tick()
            self.assertEqual(window.primary.text(), "Повторить регистрацию")
            self.assertEqual(window.mode.text(), "Регистрация · Новый")
            self.assertEqual(len(self.store.profiles()), 1)
            self.assertFalse(window.lease_until)
            window.primary.click()
            self.begin(window)
            self.assertTrue(window.attempt.enrolling)
            self.assertIsNot(window.attempt, first_attempt)
            self.assertFalse(window.attempt.samples)
            dialog.assert_called_once()
            window.finish(Feedback("Готово", outcome="enrolled", samples=self.samples))
        self.assertEqual([p.name for p in self.store.profiles()], ["Первый", "Новый"])
        self.assertIsNone(window.enrollment_name)
        self.assertEqual(window.primary.text(), "Начать проверку")

    def test_first_enrollment_permission_error_and_camera_error_keep_name_until_cancel(self):
        window = self.open_window()
        self.camera.request_permission.side_effect = lambda reply: reply(False)
        with patch("facegate.ui.enter_name", return_value="Алия") as enter_name:
            window.primary.click()
            self.app.processEvents()
            self.assertEqual(window.primary.text(), "Повторить регистрацию")
            self.camera.request_permission.side_effect = lambda reply: reply(True)
            self.camera.start.side_effect = RuntimeError("Камера занята")
            window.primary.click()
            self.begin(window)
            self.assertEqual(window.detail.text(), "Камера занята")
            self.assertEqual(window.enrollment_name, "Алия")
            self.assertEqual(window.primary.text(), "Повторить регистрацию")
            enter_name.assert_called_once()
            window.secondary.click()
        self.assertIsNone(window.enrollment_name)
        self.assertFalse(self.store.profiles())
        self.assertEqual(window.primary.text(), "Зарегистрировать лицо")

    def test_guest_can_register_from_start_screen_with_existing_local_profiles(self):
        self.store.enroll("Первый", self.samples)
        window = self.open_window()
        self.assertFalse(window.register_button.isHidden())
        self.assertFalse(window.manage_action.isEnabled())
        with patch("facegate.ui.enter_name", return_value="Гость") as name:
            window.register_button.click()
            self.begin(window)
            self.assertTrue(window.attempt.enrolling)
            self.assertTrue(window.register_button.isHidden())
            window.finish(window.attempt.deny("Лицо потеряно"))
            window.primary.click()
            self.begin(window)
            name.assert_called_once()
            self.assertEqual(window.enrollment_name, "Гость")
            window.finish(Feedback("Готово", outcome="enrolled", samples=self.samples))
        self.assertFalse(window.lease_until)
        self.assertEqual([p.name for p in self.store.profiles()], ["Первый", "Гость"])
        self.assertEqual(window.primary.text(), "Начать проверку")
        self.assertFalse(window.register_button.isHidden())

    def test_member_and_expired_owner_session_cannot_manage_profiles(self):
        self.store.enroll("Первый", self.samples)
        self.store.enroll("Второй", self.samples)
        window = self.open_window()
        with patch("facegate.ui.ProfilesDialog") as dialog:
            window.unlock_access(Feedback("Готово", identity=window.profiles[1]))
            window.request_profiles()
            window.unlock_access(Feedback("Готово", identity=window.profiles[0]))
            window.lease_until = monotonic() - 1
            window.request_profiles()
            dialog.assert_not_called()
