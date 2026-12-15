import unittest
from pathlib import Path

import cv2
import numpy as np

from rescue_bogu.screen_controls import ScreenControls
from rescue_bogu.vision import VisionError


FIXTURES = Path(__file__).parent / "fixtures"


def read_image(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


class ScreenControlTests(unittest.TestCase):
    def setUp(self):
        self.controls = ScreenControls()

    def test_zero_counter_stops_but_fifteen_is_nonzero(self):
        self.assertEqual(self.controls.read_remaining_count(read_image(FIXTURES / "reset_dialog.png")), 0)
        self.assertGreater(self.controls.read_remaining_count(read_image(FIXTURES / "remaining_count_15.png")), 0)
        full = read_image(FIXTURES / "reset_dialog.png")
        panel = full[88:597, 50:957].copy()
        self.assertEqual(self.controls.read_remaining_count(panel), 0)

    def test_reset_dialog_checks_exact_default_payment_selection(self):
        read = self.controls.read_reset_dialog(read_image(FIXTURES / "reset_dialog.png"))
        self.controls.validate_reset_dialog(read)
        self.assertGreaterEqual(read.text_template_score, 0.99)
        self.assertGreaterEqual(read.point_unchecked_score, 0.99)
        self.assertGreaterEqual(read.bound_checked_score, 0.99)
        self.assertGreaterEqual(read.confirm_button_score, 0.99)
        full = read_image(FIXTURES / "reset_dialog.png")
        panel = full[88:597, 50:957].copy()
        panel_read = self.controls.read_reset_dialog(panel)
        self.controls.validate_reset_dialog(panel_read)

    def test_reset_dialog_rejects_a_non_dialog_frame(self):
        with self.assertRaises(VisionError):
            self.controls.read_reset_dialog(read_image(FIXTURES / "board_all_rescued.png"))


if __name__ == "__main__":
    unittest.main()
