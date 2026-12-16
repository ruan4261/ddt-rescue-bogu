import random
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from tests.panel_fixtures import panel_frame

from rescue_bogu.exact_planner import ExactExpectedPlanner
from rescue_bogu.line_planner import HybridPlanner
from rescue_bogu.model import (Board, GameState, Move, TargetType, apply_move,
                               available_clues, clue_counts, draw_clue, legal_moves)
from rescue_bogu.planner import Planner, PlannerConfig, SearchCancelled
from rescue_bogu.play import _enable_ten, _read_live, _reset_and_load_round
from rescue_bogu.records import analyze
from rescue_bogu.rollout import FULL_MASK, RolloutPolicy
from rescue_bogu.screen_controls import BUTTONS, ScreenControls, SecondaryPasswordRequired
from rescue_bogu.vision import GameVision, InputConflict, VisionError


class StrategyTests(unittest.TestCase):
    def test_prompts_and_legal_clicks_are_separate(self):
        board = Board((6, 1, 1) + (0,) * 46)
        state = GameState(board)
        self.assertEqual(available_clues(state), (0, 1, 6))
        self.assertIn(Move(0, 0), legal_moves(state, 2))
        draws = [draw_clue(clue_counts(state), (i + .5) / 49) for i in range(49)]
        self.assertEqual([draws.count(i) for i in range(7)], [46, 2, 0, 0, 0, 0, 1])
        after = apply_move(state, 6, Move(0, 0))
        self.assertEqual(clue_counts(after), (45, 1, 0, 0, 0, 0, 0))
        self.assertEqual(dict(RolloutPolicy(board).distribution(FULL_MASK ^ after.rescued_mask)),
                         {0: 45, 1: 1})
        self.assertEqual(available_clues(apply_move(after, 1, Move(0, 2))), (0,))

    def test_exact_uses_remaining_frequencies(self):
        # All seven diagonal cells win immediately. The extra non-diagonal
        # cell has a distinct type and needs one further click.
        board = Board((0, 1) + (0,) * 47)
        remaining = sum(1 << (8 * i) for i in range(7)) | 2
        state = GameState(board, FULL_MASK ^ remaining)
        self.assertAlmostEqual(ExactExpectedPlanner(board).expected_remaining_clicks(state), 1 + 1/8)

    def test_same_samples_different_objectives(self):
        board = Board((0, 0) + (1,) * 47)
        state = GameState(board)
        fast, steady = Move(0, 0), Move(0, 1)

        def simulate(policy, frozen, effects, samples, *args):
            samples[fast].extend([3] * 80 + [24] * 20)
            samples[steady].extend([6] * 100)
            return True

        for strategy, expected in (("aggressive", fast), ("conservative", steady)):
            planner = HybridPlanner(board, strategy=strategy)
            with patch.object(planner.rollout_planner, "_simulate", side_effect=simulate):
                plan = planner.choose_move(state, 0)
            self.assertEqual(plan.move, expected)
            self.assertTrue(planner.line_planner.replies)
            report = analyze(state, TargetType(0), plan, planner)
            self.assertEqual(report["leader"], expected.index)
            self.assertEqual(report["config"]["strategy"], strategy)
            self.assertEqual(report["candidates"][0]["cell"], expected.index)
            self.assertGreater(report["candidates"][1]["paired"]["gap"], 0)

    def test_simulations_never_draw_extinct_clues(self):
        board = Board.random(random.Random(45))
        policy = RolloutPolicy(board)
        advance = policy.advance

        def check(mask, clue):
            self.assertTrue(policy.classes[clue] & mask)
            return advance(mask, clue)

        with patch.object(policy, "advance", side_effect=check) as spy:
            Planner(PlannerConfig(rollouts=49), policy=policy).choose_move(GameState(board), 6)
            self.assertTrue(spy.called)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.vision = GameVision()
        self.controls = ScreenControls()
        self.args = Namespace(startup_timeout=3, poll_interval=.001)
        self.window = Mock()
        self.frame = panel_frame()
        self.lock = self.frame.copy()
        self.lock[224:246, 325:404] = self.controls._lock_title[:, :, None]
        self.lock[276:297, 416:590, 2] = self.controls._lock_message
        self.fixtures = Path(__file__).parent / "fixtures"

    def test_lock_stops_before_or_after_confirm(self):
        dialog = self.vision._read_image(self.fixtures / "reset_dialog.png")
        ten = self.frame.copy()
        for name in ("multiplier_1", "ten_blue"):
            self.controls._crop(self.frame, BUTTONS[name])[:] = self.controls._templates[name]
        for name in ("ten_terms", "ten_ok"):
            self.controls._crop(ten, BUTTONS[name])[:] = self.controls._templates[name]
        for confirm in (False, True):
            for mode, popup in (("reset", dialog), ("ten", ten)):
                with self.subTest(confirm=confirm, mode=mode):
                    window = Mock()
                    window.capture.side_effect = ([popup, popup] if confirm else []) + [self.lock]
                    with self.assertRaisesRegex(SecondaryPasswordRequired, "解除二级密码"):
                        if mode == "ten":
                            _enable_ten(window, self.vision, self.controls, self.args, self.frame, Mock(), None)
                        else:
                            _reset_and_load_round(window, self.vision, self.controls, self.args, Mock(), None, self.frame)
                    self.assertEqual(window.click.call_count, 2 if confirm else 1)

    def test_client_coordinates_and_lock_feature_pair(self):
        for frame in (self.lock, self.lock[28:], self.lock[88:597, 50:957]):
            with self.assertRaises(SecondaryPasswordRequired):
                self.controls.check_lock(frame)
        self.lock[276:297] = 0
        self.controls.check_lock(self.lock)
        full = self.vision._read_image(self.fixtures / "reset_dialog.png")
        self.controls.validate_reset_dialog(self.controls.read_reset_dialog(full[28:]))
        self.assertEqual(self.controls.read_remaining_count(full[28:]), 0)
        self.assertEqual(self.vision.read_hint(full).clue, self.vision.read_hint(full[28:]).clue)
        self.assertEqual(self.vision.click_point(Move(0, 0)), (122, 148))
        self.assertEqual(self.vision.config.reset_confirm_point, (426, 344))

    def test_obscured_cost_resets_confirmation_sequence(self):
        dialog = self.vision._read_image(self.fixtures / "reset_dialog.png")[88:597, 50:957]
        fresh = self.vision._read_image(self.fixtures / "remaining_count_15.png")
        bad = dialog.copy()
        bad[208:227, 412:444] = 255
        with self.assertRaisesRegex(VisionError, "3000"):
            self.controls.validate_reset_dialog(self.controls.read_reset_dialog(bad))
        self.vision.read_board(fresh)
        self.window.capture.side_effect = [dialog, bad, dialog, dialog, fresh, fresh]
        click_frames = []
        self.window.click.side_effect = lambda *xy: click_frames.append(self.window.capture.call_count)
        _reset_and_load_round(self.window, self.vision, self.controls, self.args, Mock(), None, dialog)
        self.assertEqual(click_frames, [0, 4])

    def test_transient_multiplier_and_count_wait_for_two_frames(self):
        controls, vision = Mock(), Mock()
        vision.read_board.return_value = GameState(Board((0,) * 49))
        vision.read_hint.return_value = Namespace(clue=0, confident=True)
        controls.read_multiplier.side_effect = [None, 10, 1, 1, 1, 1]
        controls.read_remaining_count.side_effect = [VisionError("遮挡"), 0, 1, 1]
        self.window.capture.return_value = self.frame
        _read_live(self.window, vision, self.args, None, controls=controls, factor=1)
        self.assertEqual(self.window.capture.call_count, 6)
        self.window.click.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Win32 input")
    def test_no_input_on_focus_change_mouse_motion_or_stop(self):
        from rescue_bogu import desktop
        info = Namespace(hwnd=123, left=0, top=0)
        window = desktop.DesktopWindow(info)
        window._captured_size = (1000, 600)
        with patch.object(desktop, "user32") as api, patch.object(window, "refresh_rect", return_value=info), \
                patch.object(window, "_client_geometry", return_value=(0, 0, 1000, 600)):
            api.GetForegroundWindow.return_value = 123
            api.GetAncestor.return_value = 999
            api.GetAsyncKeyState.return_value = 0
            with self.assertRaises(InputConflict):
                window.click(100, 100)
            api.GetAncestor.return_value = 123
            positions = iter([1, 2])
            def move(point):
                point._obj.x = next(positions)
                return True
            api.GetCursorPos.side_effect = move
            with self.assertRaises(InputConflict):
                window.click(100, 100)
            window.stop_event = Event()
            window.stop_event.set()
            with self.assertRaises(SearchCancelled):
                window.click(100, 100)
            api.mouse_event.assert_not_called()
            api.SetCursorPos.assert_not_called()
