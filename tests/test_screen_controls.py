import unittest
from pathlib import Path

import cv2
import numpy as np

from rescue_bogu.screen_controls import ScreenControls
from rescue_bogu.vision import VisionError
from tests.panel_fixtures import embed, panel_frame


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

    def test_single_digits_with_small_loops_are_nonzero(self):
        # Foreground masks from the 9 and 18 screenshots. Rotate 9 for a synthetic 6.
        nine = (
            ".###..",
            "#...#.",
            "#....#",
            "#....#",
            "#...##",
            ".###.#",
            ".....#",
            ".....#",
            ".#..#.",
            "..##..",
        )
        eight = (
            ".####.",
            "#....#",
            "#....#",
            "#....#",
            ".####.",
            ".#..#.",
            "#....#",
            "#....#",
            "#....#",
            ".####.",
        )
        six = [row[::-1] for row in reversed(nine)]
        for digit, rows in [(9, nine), (6, six), (8, eight)]:
            with self.subTest(digit=digit):
                frame = panel_frame()
                mask = np.array([list(row) for row in rows]) == "#"
                frame[332:342, 786:792][mask] = (0, 220, 255)
                self.assertGreater(self.controls.read_remaining_count(frame), 0)

    def test_broken_zero_needs_recheck(self):
        for missing in (1, 5):
            with self.subTest(missing=missing):
                frame = read_image(FIXTURES / "reset_dialog.png")
                frame[334:334+missing, 786] = 0
                with self.assertRaises(VisionError):
                    self.controls.read_remaining_count(frame)

    def test_three_digit_counter_and_obscured_last_column(self):
        # Foreground of 125 at its observed panel position, independent of COUNT_ROI.
        rows = (
            "..#.....###...#####",
            "###....#...#..#....",
            "..#....#...#..#....",
            "..#........#..####.",
            "..#.......#...#...#",
            "..#.......#.......#",
            "..#......#........#",
            "..#.....#.....#...#",
            "..#....#...#..#...#",
            "#####..#####...###.",
        )
        frame = panel_frame()
        mask = np.array([list(row) for row in rows]) == "#"
        frame[332:342, 780:799][mask] = (0, 220, 255)
        for width, height, left, top in [(1000, 628, 0, 28), (1004, 628, 2, 26),
                                         (1920, 1080, 706, 340)]:
            with self.subTest(size=(width, height)):
                host = embed(frame[28:], width, height, left, top)
                self.assertGreater(self.controls.read_remaining_count(host), 0)
        frame[332:342, 798] = 0
        with self.assertRaises(VisionError):
            self.controls.read_remaining_count(frame)

    def test_multi_digit_count_ending_in_zeros(self):
        zero = read_image(FIXTURES / "reset_dialog.png")[332:342, 786:792]
        one = read_image(FIXTURES / "remaining_count_15.png")[238:248, 733:738]
        frame = panel_frame()
        frame[332:342, 777:782] = one
        for x in (783, 790, 797):
            frame[332:342, x:x+6] = zero
        self.assertGreater(self.controls.read_remaining_count(frame), 0)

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
