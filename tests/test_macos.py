"""Regression tests for void macOS callbacks connected to Qt permission signals."""

import sys
import unittest
from unittest.mock import Mock, patch

if sys.platform == "darwin":
    from facegate import macos


@unittest.skipUnless(sys.platform == "darwin", "AVFoundation is specific to macOS")
class MacOSPermissionTests(unittest.TestCase):
    def test_camera_permission_completion_does_not_forward_qt_signal_return_value(self):
        device = Mock()
        device.authorizationStatusForMediaType_.return_value = (
            macos.av.AVAuthorizationStatusNotDetermined
        )
        reply = Mock(return_value=True)

        with patch.object(macos.av, "AVCaptureDevice", device):
            macos.Camera.request_permission(reply)

        complete = device.requestAccessForMediaType_completionHandler_.call_args.args[1]
        for allowed in (True, False):
            with self.subTest(allowed=allowed):
                self.assertIsNone(complete(allowed))
                reply.assert_called_with(allowed)


if __name__ == "__main__":
    unittest.main()
