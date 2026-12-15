import unittest
from argparse import Namespace
from unittest.mock import Mock

import cv2
import numpy as np

from rescue_bogu.play import _enable_ten
from rescue_bogu.screen_controls import ScreenControls, BUTTONS
from rescue_bogu.vision import GameVision, VisionError


class TenfoldTests(unittest.TestCase):
    def setUp(self):
        self.controls = ScreenControls()
        self.frame = np.zeros((628, 1000, 3), dtype=np.uint8)
        self.put(self.frame, "ten_blue")
        self.yellow = (54, 230, 248)
        cv2.line(self.frame, (885, 440), (892, 447), self.yellow, 2)
        cv2.line(self.frame, (885, 447), (892, 440), self.yellow, 2)
        cv2.line(self.frame, (902, 439), (900, 447), self.yellow, 2)
        self.dialog = self.frame.copy()
        for name in ("ten_terms", "ten_ok"):
            self.put(self.dialog, name)

    def put(self, frame, name):
        self.controls._crop(frame, BUTTONS[name])[:] = self.controls._templates[name]

    def enable(self, window):
        _enable_ten(window, GameVision(), self.controls,
                    Namespace(startup_timeout=2, poll_interval=0.001), self.frame, Mock(), None)

    def test_only_multiplier_changes(self):
        self.assertEqual(self.controls.read_multiplier(self.frame), 1)
        ten = self.frame.copy()
        cv2.ellipse(ten, (911, 443), (3, 4), 0, 0, 360, self.yellow, 2)
        self.assertEqual(self.controls.read_multiplier(ten), 10)
        window = Mock()
        window.capture.side_effect = [self.dialog, self.dialog, self.frame, ten, ten]
        self.enable(window)
        self.assertEqual(window.click.call_count, 2)

    def test_no_second_confirmation_on_insufficient_funds(self):
        error = self.dialog.copy()
        self.put(error, "insufficient")
        window = Mock()
        window.capture.side_effect = [self.dialog, self.dialog, error]
        with self.assertRaisesRegex(VisionError, "绑定点券不足"):
            self.enable(window)
        self.assertEqual(window.click.call_count, 2)

    def test_unknown_cost_rejected(self):
        self.assertTrue(self.controls.ten_dialog(self.dialog))
        self.dialog[265:282, 405:414] = 0
        self.assertFalse(self.controls.ten_dialog(self.dialog))
