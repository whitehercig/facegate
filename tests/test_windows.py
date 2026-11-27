import os
import sys
import unittest
from unittest.mock import Mock, patch

if sys.platform == "win32":
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QApplication
    from facegate import windows


@unittest.skipUnless(sys.platform == "win32", "Windows camera backend")
class WindowsCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_frames_preserve_bgr_and_do_not_repeat(self):
        image = QImage(5, 7, QImage.Format.Format_RGBA8888)
        image.fill(QColor(10, 20, 30))
        frame = windows.QVideoFrame(image)
        frame.setStartTime(10)
        inbox = windows.FrameInbox()
        inbox.receive(frame)
        _, bgr = inbox.take()
        self.assertEqual(bgr.shape, (7, 5, 3))
        self.assertEqual(bgr[0, 0].tolist(), [30, 20, 10])
        inbox.receive(frame)
        self.assertIsNone(inbox.take())

    def test_unrecognized_device_is_never_opened(self):
        device = Mock()
        device.id.return_value = b"not-an-installed-camera"
        self.assertEqual(windows.hardware_bus(device), "")
        with patch.object(windows.QMediaDevices, "videoInputs", return_value=[device]):
            with patch.object(windows, "QCamera") as open_camera:
                with self.assertRaisesRegex(RuntimeError, "камера"):
                    windows.Camera().start()
                open_camera.assert_not_called()
