"""macOS device authentication and a camera source restricted to built-in hardware."""

import logging
from threading import Lock
from time import monotonic

import AVFoundation as av
import CoreMedia
import libdispatch as dispatch
import LocalAuthentication as la
import numpy as np
import objc
import Quartz
from Foundation import NSObject


def _notify_permission(reply, allowed):
    # PyObjC requires a None return from the system's void completion blocks.
    # Qt's Signal.emit returns a bool and can raise if the window has closed.
    try:
        reply(bool(allowed))
    except RuntimeError:
        logging.exception("Could not deliver a macOS permission result")


class _VideoDelegate(
    NSObject, protocols=[objc.protocolNamed("AVCaptureVideoDataOutputSampleBufferDelegate")]
):
    def captureOutput_didOutputSampleBuffer_fromConnection_(self, output, sample, connection):
        try:
            buffer = CoreMedia.CMSampleBufferGetImageBuffer(sample)
            timestamp = CoreMedia.CMTimeGetSeconds(
                CoreMedia.CMSampleBufferGetPresentationTimeStamp(sample)
            )
            if buffer is None or not np.isfinite(timestamp) or timestamp <= self.last_timestamp:
                return
            self.last_timestamp = timestamp
            captured = monotonic()
            if Quartz.CVPixelBufferLockBaseAddress(buffer, Quartz.kCVPixelBufferLock_ReadOnly) != 0:
                return
            try:
                width = Quartz.CVPixelBufferGetWidth(buffer)
                height = Quartz.CVPixelBufferGetHeight(buffer)
                stride = Quartz.CVPixelBufferGetBytesPerRow(buffer)
                base = Quartz.CVPixelBufferGetBaseAddress(buffer)
                bgra = np.frombuffer(base.as_buffer(stride * height), dtype=np.uint8)
                bgr = (
                    bgra.reshape(height, stride)[:, : width * 4]
                    .reshape(height, width, 4)[:, :, :3]
                    .copy()
                )
            finally:
                Quartz.CVPixelBufferUnlockBaseAddress(buffer, Quartz.kCVPixelBufferLock_ReadOnly)
        except Exception as error:
            with self.lock:
                self.error = error
            return
        with self.lock:
            self.latest = (captured, bgr)


class Camera:
    def __init__(self):
        self.session = None
        self.delegate = None
        self.output = None
        self.queue = None

    @staticmethod
    def request_permission(reply):
        status = av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo)
        if status == av.AVAuthorizationStatusNotDetermined:

            def completed(allowed):
                _notify_permission(reply, allowed)

            av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                av.AVMediaTypeVideo, completed
            )
        else:
            reply(status == av.AVAuthorizationStatusAuthorized)

    @staticmethod
    def built_in_device():
        discovery = (
            av.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
                [av.AVCaptureDeviceTypeBuiltInWideAngleCamera],
                av.AVMediaTypeVideo,
                av.AVCaptureDevicePositionUnspecified,
            )
        )
        return next((device for device in discovery.devices() if device.isConnected()), None)

    def start(self):
        device = self.built_in_device()
        if device is None:
            raise RuntimeError("Встроенная камера Mac не найдена.")
        source, _error = av.AVCaptureDeviceInput.deviceInputWithDevice_error_(device, None)
        if source is None:
            raise RuntimeError("Не удалось подключить встроенную камеру.")
        session = av.AVCaptureSession.alloc().init()
        if session.canSetSessionPreset_(av.AVCaptureSessionPreset640x480):
            session.setSessionPreset_(av.AVCaptureSessionPreset640x480)
        output = av.AVCaptureVideoDataOutput.alloc().init()
        output.setVideoSettings_(
            {Quartz.kCVPixelBufferPixelFormatTypeKey: Quartz.kCVPixelFormatType_32BGRA}
        )
        output.setAlwaysDiscardsLateVideoFrames_(True)
        if not session.canAddInput_(source) or not session.canAddOutput_(output):
            raise RuntimeError("Встроенная камера недоступна.")
        session.beginConfiguration()
        session.addInput_(source)
        session.addOutput_(output)
        session.commitConfiguration()

        delegate = _VideoDelegate.alloc().init()
        delegate.lock = Lock()
        delegate.latest = None
        delegate.error = None
        delegate.last_timestamp = float("-inf")
        queue = dispatch.dispatch_queue_create(b"local.facegate.camera", None)
        self.session, self.output, self.delegate, self.queue = session, output, delegate, queue
        output.setSampleBufferDelegate_queue_(delegate, queue)
        session.startRunning()

    def latest(self):
        if self.delegate is None:
            return None
        with self.delegate.lock:
            if self.delegate.error is not None:
                raise RuntimeError("Не удалось обработать кадр с камеры.") from self.delegate.error
            frame = self.delegate.latest
            self.delegate.latest = None
            return frame

    def stop(self):
        if self.session is not None:
            self.session.stopRunning()
            self.output.setSampleBufferDelegate_queue_(None, None)
            self.session = self.output = self.delegate = self.queue = None


class DeviceOwner:
    def __init__(self):
        self.context = None

    def authenticate(self, reason, reply):
        self.context = la.LAContext.alloc().init()
        policy = la.LAPolicyDeviceOwnerAuthentication
        available, _error = self.context.canEvaluatePolicy_error_(policy, None)
        if not available:
            reply(False)
            return

        def completed(allowed, _error):
            _notify_permission(reply, allowed)

        self.context.evaluatePolicy_localizedReason_reply_(policy, reason, completed)
