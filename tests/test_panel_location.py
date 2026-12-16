import sys
import unittest
from argparse import Namespace
from unittest.mock import Mock, call, patch

import numpy as np

from rescue_bogu.model import GameState, Move
from rescue_bogu.play import _button_click, _enable_ten, _read_live, _reset_and_load_round
from rescue_bogu.records import snapshot
from rescue_bogu.screen_controls import BUTTONS, ScreenControls, SecondaryPasswordRequired
from rescue_bogu.vision import GameVision, PanelNotFound, VisionError
from tests.panel_fixtures import embed, fixture, panel_frame


class PanelLocationTests(unittest.TestCase):
    def setUp(self):
        self.vision = GameVision()
        self.controls = ScreenControls(self.vision.locator)
        self.panel = fixture("remaining_count_15.png")
        self.args = Namespace(startup_timeout=5, poll_interval=.001)

    def test_same_content_in_launchers_and_browser(self):
        expected = self.vision.read_board(self.panel)
        for w, h, left, top in [(1000, 628, 51, 94), (1004, 628, 53, 92),
                                (1000, 600, 51, 66), (1920, 1080, 862, 417)]:
            with self.subTest(size=(w, h)):
                frame = embed(self.panel, w, h, left, top)
                frame.setflags(write=False)
                board = self.vision.read_board(frame)
                hint = self.vision.read_hint(frame)
                self.assertEqual((board.board, board.rescued_mask), (expected.board, 0))
                self.assertEqual(self.vision.click_point(Move(0, 0)), (left+71, top+82))
                self.assertEqual(self.vision.config.reset_button_point, (left+682, top+207))
                self.assertTrue(hint.confident)
                self.assertEqual(hint.clue, 5)
                self.assertEqual(self.controls.read_multiplier(frame), 1)
                self.assertTrue(self.controls.matches(frame, "ten_blue"))
                self.assertTrue(self.controls.has_free_reset(frame))
                self.assertEqual(self.controls.read_remaining_count(frame), 1)
                data = snapshot(self.vision, frame, GameState(board.board), hint)
                self.assertEqual(data["hint_jpg"], self.reference_hint)

    @property
    def reference_hint(self):
        import base64
        import cv2
        return base64.b64encode(cv2.imencode(".jpg", self.panel[70:192, 614:744],
                                            [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()

    def test_focus_prompt_relative_to_game_in_large_browser(self):
        frame = embed(self.panel, 1920, 1080, 990, 509)
        prompt = self.vision._focus_overlay_template
        frame[751:751+len(prompt), 1375:1375+prompt.shape[1]] = prompt
        with self.assertRaisesRegex(VisionError, "失焦遮罩"):
            self.vision.read_board(frame)

    def test_rejects_missing_or_ambiguous_content_even_at_old_sizes(self):
        with self.assertRaises(PanelNotFound):
            self.vision.read_board(np.zeros((628, 1000, 3), np.uint8))
        frame = np.hstack((self.panel, self.panel))
        with self.assertRaisesRegex(VisionError, "多个"):
            self.controls.read_remaining_count(frame)
        # One obscured label is allowed, one remaining label is insufficient.
        masked = self.panel.copy()
        masked[:38] = 0
        self.assertEqual(self.vision.locator.locate(masked), (-51, -94))
        masked[45:90, 600:770] = 0
        with self.assertRaises(PanelNotFound):
            self.vision.locator.locate(masked)

    def test_scroll_requires_two_new_frames_then_moves_every_click(self):
        frames = [embed(self.panel, 1280, 900, 206, y) for y in (224, 117, 117)]
        window = Mock()
        window.capture.side_effect = frames
        frame, _, _ = _read_live(window, self.vision, self.args, None, controls=self.controls, factor=1)
        self.assertEqual(window.capture.call_count, 3)
        self.assertEqual(self.vision.click_point(Move(0, 0)), (277, 199))
        _button_click(window, self.vision, frame, (869, 384), None)
        window.click.assert_called_once_with(1024, 407)

    def test_moved_reset_dialog_restarts_confirmation(self):
        start = embed(self.panel, 1004, 628, 53, 92)
        start[254:278, 667:706] = 0
        modal = fixture("reset_dialog.png")[28:]
        first = embed(modal, 1280, 900, 110, 185)
        moved = embed(modal, 1280, 900, 110, 120)
        window = Mock()
        window.capture.side_effect = [first, moved, moved, start, start]
        _reset_and_load_round(window, self.vision, self.controls, self.args, Mock(), None, start)
        self.assertEqual(window.click.call_args_list, [call(735, 299), call(536, 464)])

    def test_ten_dialog_and_password_in_browser(self):
        start = embed(self.panel, 1366, 890, 196, 131)
        popup = panel_frame()
        for name in ("ten_terms", "ten_ok"):
            self.controls._crop(popup, BUTTONS[name])[:] = self.controls._templates[name]
        moved = embed(popup[28:], 1366, 890, 203, 116)
        lock = panel_frame()
        lock[224:246, 325:404] = self.controls._lock_title[:, :, None]
        lock[276:297, 416:590, 2] = self.controls._lock_message
        window = Mock()
        window.capture.side_effect = [moved, moved, embed(lock, 1366, 890, 203, 88)]
        with self.assertRaises(SecondaryPasswordRequired):
            _enable_ten(window, self.vision, self.controls, self.args, start, Mock(), None)
        self.assertEqual(window.click.call_args_list, [call(863, 478), call(543, 519)])

    @unittest.skipUnless(sys.platform == "win32", "Win32 capture")
    def test_browser_toolbar_only_retries_visible_capture(self):
        from rescue_bogu.desktop import DesktopWindow
        window = DesktopWindow(Mock())
        window.locator = self.vision.locator
        page = embed(self.panel, 1920, 1080, 178, 288)
        with patch.object(window, "activate"), patch.object(window, "_capture_client",
                side_effect=[np.zeros_like(page), page]):
            with self.assertRaises(PanelNotFound):
                window.capture()
            self.assertTrue(window._use_screen)
            self.assertIsNone(window._captured_size)
            self.assertIs(window.capture(), page)
            self.assertEqual(window._captured_size, (1920, 1080))
