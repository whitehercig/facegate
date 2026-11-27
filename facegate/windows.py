"""Capture from a Windows camera selected by its device interface."""

import ctypes
import os
from threading import Lock
from time import monotonic
from uuid import UUID

import numpy as np
from PySide6.QtCore import QObject, Qt, Slot
from PySide6.QtGui import QImage

# This backend exposes the Media Foundation symbolic link as QCameraDevice.id().
os.environ["QT_MEDIA_BACKEND"] = "windows"
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoFrame, QVideoSink


class DevicePropertyKey(ctypes.Structure):
    _fields_ = [("format_id", ctypes.c_ubyte * 16), ("property_id", ctypes.c_uint32)]

    def __init__(self, guid, number):
        super().__init__((ctypes.c_ubyte * 16).from_buffer_copy(UUID(guid).bytes_le), number)


INSTANCE_ID = DevicePropertyKey("78c34fc8-104a-4aca-9ea4-524d52996e57", 256)
ENUMERATOR_NAME = DevicePropertyKey("a45c254e-df1c-4efd-8020-67d146a850e0", 24)


def device_property(get_property, device, key):
    value = ctypes.create_unicode_buffer(512)
    size = ctypes.c_uint32(ctypes.sizeof(value))
    kind = ctypes.c_uint32()
    status = get_property(device, ctypes.byref(key), ctypes.byref(kind), value, ctypes.byref(size), 0)
    if status == 0 and kind.value == 0x12:  # DEVPROP_TYPE_STRING
        return value.value
    return ""


def hardware_bus(device):
    config = ctypes.windll.cfgmgr32
    link = bytes(device.id()).decode("utf-8")
    instance = device_property(config.CM_Get_Device_Interface_PropertyW, link, INSTANCE_ID)
    node = ctypes.c_uint32()
    if not instance or config.CM_Locate_DevNodeW(ctypes.byref(node), instance, 0) != 0:
        return ""
    return device_property(config.CM_Get_DevNode_PropertyW, node, ENUMERATOR_NAME).upper()


class FrameInbox(QObject):
    def __init__(self):
        super().__init__()
        self.lock = Lock()
        self.pending = None
        self.last_timestamp = -1

    @Slot(QVideoFrame)
    def receive(self, frame):
        if not frame.isValid():
            return
        timestamp = frame.startTime()
        with self.lock:
            if timestamp >= 0:
                if timestamp <= self.last_timestamp:
                    return
                self.last_timestamp = timestamp
            self.pending = monotonic(), QVideoFrame(frame)

    def take(self):
        with self.lock:
            pending, self.pending = self.pending, None
        if pending is None:
            return None
        captured, frame = pending
        image = frame.toImage().convertToFormat(QImage.Format.Format_BGR888)
        if image.isNull():
            raise RuntimeError("Не удалось прочитать цветной кадр с камеры.")
        pixels = np.ndarray(
            (image.height(), image.width(), 3), dtype=np.uint8, buffer=image.constBits(),
            strides=(image.bytesPerLine(), 3, 1),
        )
        return captured, pixels.copy()


class Camera:
    permission_hint = "Разрешите классическим приложениям доступ к камере в параметрах Windows."

    def __init__(self):
        self.device = None
        self.session = None
        self.inbox = None

    @staticmethod
    def request_permission(reply):
        # Windows enforces desktop camera privacy settings when the device is opened.
        reply(True)

    def start(self):
        devices = sorted(QMediaDevices.videoInputs(), key=lambda device: not device.isDefault())
        for device in devices:
            if hardware_bus(device) not in ("USB", "PCI", "ACPI"):
                continue
            formats = [
                fmt for fmt in device.videoFormats()
                if fmt.maxFrameRate() >= 10 and fmt.pixelFormat().name not in
                ("Format_Y8", "Format_Y16", "Format_Invalid")
            ]
            if formats:
                break
        else:
            raise RuntimeError("Цветная камера не найдена. Подключите USB-камеру. " + self.permission_hint)

        preferred = min(formats, key=lambda fmt: (
            abs(fmt.resolution().width() - 640) + abs(fmt.resolution().height() - 480),
            abs(fmt.maxFrameRate() - 30),
        ))
        self.device = QCamera(device)
        self.device.setCameraFormat(preferred)
        self.session = QMediaCaptureSession()
        self.inbox = FrameInbox()
        sink = QVideoSink(self.session)
        sink.videoFrameChanged.connect(self.inbox.receive, Qt.ConnectionType.DirectConnection)
        self.session.setCamera(self.device)
        self.session.setVideoSink(sink)
        self.device.start()

    def latest(self):
        if self.device is None:
            return None
        if self.device.error() != QCamera.Error.NoError:
            raise RuntimeError("Камера недоступна. Закройте приложения с камерой. " + self.permission_hint)
        return self.inbox.take()

    def stop(self):
        if self.device is not None:
            self.device.stop()
            self.session.setCamera(None)
            self.session.setVideoSink(None)
            self.session = self.device = self.inbox = None
