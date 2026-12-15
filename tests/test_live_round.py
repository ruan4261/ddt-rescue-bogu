import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from rescue_bogu.model import Board, GameState, Move
from rescue_bogu.play import FULL_MASK, _prepare_round, _read_live, _verify_click
from rescue_bogu.screen_controls import BUTTONS, ScreenControls
from rescue_bogu.vision import GameVision, VisionError


class LiveRoundTests(unittest.TestCase):
    def setUp(self):
        self.controls = ScreenControls()
        self.vision = GameVision()
        self.window = Mock()
        self.args = Namespace(startup_timeout=3, verify_timeout=2, poll_interval=0.001)
        self.board = Board((0,) * 49)
        self.frame = np.zeros((628, 1000, 3), np.uint8)

    def put(self, name):
        self.controls._crop(self.frame, BUTTONS[name])[:] = self.controls._templates[name]

    def prepare(self, mask, ten=True):
        with patch("rescue_bogu.play._read_live", return_value=(
                self.frame, GameState(self.board, mask), None)):
            return _prepare_round(self.window, self.vision, self.controls, self.args,
                                  Mock(), None, Mock(), 1, ten)

    def test_real_ten_label_with_open_zero_resumes_without_click(self):
        self.put("multiplier_10")
        self.assertEqual(self.controls.read_multiplier(self.frame), 10)
        self.assertEqual(self.controls.read_multiplier(self.frame[88:597, 50:957]), 10)
        for mask in (0, 16):
            self.assertEqual(self.prepare(mask), 10)
        self.assertEqual(self.prepare(16, ten=False), 10)
        self.window.click.assert_not_called()

    def test_partial_single_round_cannot_buy_ten(self):
        self.put("multiplier_1")
        with self.assertRaisesRegex(VisionError, "本局已进行"):
            self.prepare(16)
        self.window.click.assert_not_called()

    def test_completed_round_resets_before_ten(self):
        self.put("multiplier_1")
        self.put("ten_blue")
        new_round = self.frame, GameState(self.board), None
        actions = Mock()
        actions.reset.return_value = new_round
        with patch("rescue_bogu.play._reset_and_load_round", actions.reset), \
             patch("rescue_bogu.play._enable_ten", actions.enable):
            self.assertEqual(self.prepare(FULL_MASK), 10)
        self.assertEqual([item[0] for item in actions.mock_calls], ["reset", "enable"])

    def test_transient_ice_is_rechecked_before_planning(self):
        vision = Mock()
        vision.read_board.side_effect = [GameState(self.board, mask) for mask in (0, 0, 1, 1)]
        vision.read_hint.return_value = Namespace(clue=0, confident=True)
        _, state, _ = _read_live(self.window, vision, self.args, None, confirmed=1)
        self.assertEqual(state.rescued_mask, 1)
        self.assertEqual(self.window.capture.call_count, 4)
        self.window.click.assert_not_called()

    def test_two_identical_obscured_frames_do_not_change_layout(self):
        frame = self.vision._read_image(Path(__file__).parent / "fixtures" / "remaining_count_15.png")
        original = self.vision.read_board(frame)
        masked = frame.copy()
        self.vision._cell_search_crop(masked, 2, 5, 1, 1)[:] = 45
        self.window.capture.side_effect = [masked, masked, frame, frame]
        _, state, _ = _read_live(self.window, self.vision, self.args, None)
        self.assertEqual(self.window.capture.call_count, 4)
        self.assertEqual(state.board, original.board)
        self.assertEqual(state.rescued_mask, 0)

    def test_frozen_layout_change_waits_for_original_then_unlocks_next_round(self):
        frame = self.vision._read_image(Path(__file__).parent / "fixtures" / "remaining_count_15.png")
        board = self.vision.read_board(frame).board
        self.vision.round_board = board
        different = frame.copy()
        other = next(i for i, t in enumerate(board.cells) if t != board.cells[19])
        self.vision._cell_search_crop(different, 2, 5, 1, 1)[:] = self.vision._cell_search_crop(
            frame, *divmod(other, 7), 1, 1)
        with self.assertRaisesRegex(VisionError, "布局不符"):
            self.vision.read_board(different)
        self.assertEqual(self.vision.read_board(frame).board, board)
        self.vision.round_board = None
        self.assertNotEqual(self.vision.read_board(different).board, board)

    def test_persistent_ice_stops_without_click(self):
        vision = Mock()
        vision.read_board.return_value = GameState(self.board)
        with patch("rescue_bogu.play.time.monotonic", side_effect=[0, 1, 2, 4]):
            with self.assertRaisesRegex(VisionError, "持续显示冰块"):
                _read_live(self.window, vision, self.args, None, confirmed=1)
        self.window.click.assert_not_called()

    def test_one_frame_does_not_confirm_a_move(self):
        vision = Mock()
        vision.changed_cells.side_effect = [(0,), (), (0,), (0,)]
        cleared = _verify_click(self.window, vision, self.frame, GameState(self.board),
                                self.board.cells[0], Move(0, 0), self.args, None)
        self.assertEqual(cleared, (0,))
        self.assertEqual(self.window.capture.call_count, 4)

    def test_full_board_does_not_require_a_hint(self):
        image = self.vision._read_image(Path(__file__).parent / "fixtures" / "board_all_rescued.png")
        self.frame[138:138+len(image), 81:81+image.shape[1]] = image
        self.window.capture.return_value = self.frame
        _, state, hint = _read_live(self.window, self.vision, self.args, None)
        self.assertEqual(state.rescued_mask, FULL_MASK)
        self.assertIsNone(hint)
