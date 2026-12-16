import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from rescue_bogu.line_planner import HybridPlanner
from rescue_bogu.model import Board, GameState, legal_moves
from rescue_bogu.planner import SearchCancelled
from rescue_bogu.play import run
from rescue_bogu.records import Recorder, ReplaySettings, analyze, directories, layout_hash
from rescue_bogu.vision import GameVision


def embedded(path):
    text = path.read_text(encoding="utf8")
    return json.loads(text.split('id="record">')[1].split("</script>")[0])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.vision = GameVision()
        self.frame = self.vision._read_image(Path(__file__).parent / "fixtures" / "remaining_count_15.png")
        self.hint = self.vision.read_hint(self.frame)
        self.board = self.vision.read_board(self.frame).board
        self.state = GameState(self.board)
        self.folders = patch("rescue_bogu.records.directories", return_value=(self.root, self.root))
        self.folders.start()
        self.addCleanup(self.folders.stop)

    @patch("rescue_bogu.records.datetime")
    def test_hash_ignores_progress_and_repeated_start_does_not_overwrite(self, clock):
        clock.now.return_value = datetime(2026, 12, 16, 6, 13, 35, 123456)
        files = []
        for mask in [0, 5, 5]:
            with Recorder(Mock()) as recorder:
                recorder.start(GameState(self.board, mask), self.vision, self.frame, self.hint,
                               {1: "</script><script>"}, 1, 1, 1, False)
                files.append(recorder.path)
                recorder.finish("次数不足")
        self.assertEqual(len(set(files)), 3)
        for path, suffix in zip(files, ("", "_02", "_03")):
            data = embedded(path)
            self.assertEqual(data["layout_hash"], layout_hash(self.board))
            self.assertEqual(path.name, f"20261216_061335_{data['layout_hash'][:8]}{suffix}.html")
            self.assertEqual(len(data["layout_hash"]), 64)
            self.assertEqual(data["labels"][1], "</script><script>")
            self.assertEqual(data["result"], "次数不足")
        self.assertEqual(embedded(files[-1])["initial"]["rescued"], [0, 2])
        self.assertTrue(embedded(files[-1])["midgame"])
        self.assertNotEqual(layout_hash(self.board), layout_hash(Board(self.board.cells[::-1])))

    def test_fallback_and_user_stop(self):
        primary = self.root / "not-a-folder"
        primary.touch()
        fallback = self.root / "backup"
        notify = Mock()
        with patch("rescue_bogu.records.directories", return_value=(primary, fallback)):
            with self.assertRaises(SearchCancelled), Recorder(Mock(), notify) as rec:
                rec.start(self.state, self.vision, self.frame, self.hint, {}, 1, 1, 1, False)
                raise SearchCancelled("stop")
        self.assertEqual(rec.path.parent, fallback)
        notify.assert_called_once_with({"record_dir": fallback})
        self.assertEqual(embedded(rec.path)["result"], "手动停止")

    def test_temporary_lock_retries_same_file(self):
        notify = Mock()
        fallback = self.root / "backup"
        replace = os.replace
        attempts = []

        def held_once(src, dst):
            attempts.append(dst)
            if len(attempts) == 1:
                raise PermissionError("busy")
            replace(src, dst)

        with patch("rescue_bogu.records.directories", return_value=(self.root, fallback)):
            with Recorder(Mock(), notify) as rec:
                rec.start(self.state, self.vision, self.frame, self.hint, {}, 1, 1, 1, False)
                original = rec.path
                with patch("rescue_bogu.records.os.replace", side_effect=held_once):
                    rec.finish("胜利")
        self.assertEqual(attempts, [original, original])
        self.assertEqual(embedded(original)["result"], "胜利")
        self.assertEqual(list(self.root.iterdir()), [original])
        notify.assert_called_once_with({"record_dir": self.root})

    def test_failed_update_does_not_move_or_duplicate_replay(self):
        notify = Mock()
        fallback = self.root / "backup"
        with patch("rescue_bogu.records.directories", return_value=(self.root, fallback)):
            with Recorder(Mock(), notify) as rec:
                rec.start(self.state, self.vision, self.frame, self.hint, {}, 1, 1, 1, False)
                original = rec.path
                rec.event("pending")
                with patch("rescue_bogu.records.os.replace", side_effect=OSError("unavailable")):
                    rec.save()
                self.assertEqual(embedded(original)["events"], [])
                self.assertEqual(list(self.root.iterdir()), [original])
                rec.finish("手动停止")
        self.assertEqual(embedded(original)["events"][0][1], "pending")
        self.assertEqual(list(self.root.iterdir()), [original])
        notify.assert_called_once_with({"record_dir": self.root})

    def test_frozen_directory(self):
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(self.root / "app.exe")):
            self.assertEqual(directories()[0], self.root / "records")

    def test_remember_replay_preferences_and_restore_default(self):
        with patch("rescue_bogu.records.preferences_path", return_value=self.root / "cfg" / "replay.json"):
            self.assertEqual(ReplaySettings.load(), ReplaySettings())
            chosen = ReplaySettings(False, self.root / "测试目录")
            chosen.save()
            self.assertEqual(ReplaySettings.load(), chosen)
            ReplaySettings().save()
            self.assertEqual(ReplaySettings.load().location, self.root)

    def test_custom_folder_only(self):
        folder = self.root / "测试目录"
        notify = Mock()
        with Recorder(Mock(), notify, ReplaySettings(True, folder)) as rec:
            rec.start(self.state, self.vision, self.frame, self.hint, {}, 1, 1, 1, False)
        self.assertEqual(rec.path.parent, folder)
        self.assertEqual(list(self.root.glob("*.html")), [])
        notify.assert_called_once_with({"record_dir": folder})

    def test_custom_folder_unavailable_does_not_use_default(self):
        unavailable = self.root / "file"
        unavailable.touch()
        with Recorder(Mock(), settings=ReplaySettings(True, unavailable)) as rec:
            rec.start(self.state, self.vision, self.frame, self.hint, {}, 1, 1, 1, False)
        self.assertIsNone(rec.path)
        self.assertEqual(list(self.root.iterdir()), [unavailable])

    def test_candidate_details_come_from_original_simulations(self):
        planner = HybridPlanner(self.board)
        plan = planner.choose_move(self.state, self.hint.clue)
        data = analyze(self.state, self.hint.clue, plan, planner)
        self.assertEqual(len(data["candidates"]), len(legal_moves(self.state, self.hint.clue)))
        selected = next(c for c in data["candidates"] if c["cell"] == data["chosen"])
        self.assertEqual(selected["count"], plan.simulations)
        self.assertEqual(sum(selected["distribution"].values()), plan.simulations)
        self.assertAlmostEqual(sum(selected["samples"]) / plan.simulations, plan.expected_moves)

    def test_live_loop_preview_victory_and_multiple_rounds(self):
        info = Namespace(title="test", pid=123, width=907, height=509)
        window = Mock()
        window.capture.return_value = self.frame
        desktop = Mock()
        desktop.find_game_window.return_value = info
        desktop.DesktopWindow.return_value = window
        args = Namespace(play=False, rounds=2, startup_timeout=4, poll_interval=.001, verify_timeout=1)
        # Only the king at (1,7) remains frozen on row one.
        state = GameState(self.board, 63)
        def read(window, vision, *args, **kwargs):
            vision.read_board(self.frame)
            return self.frame, state, self.hint
        full = GameState(state.board, (1 << 49)-1)
        with patch.dict(sys.modules, {"rescue_bogu.desktop": desktop}), \
             patch("rescue_bogu.play._read_live", side_effect=read), \
             patch("rescue_bogu.play._verify_click", return_value=(6,)), \
             patch("rescue_bogu.play._wait_for_full_rescue", return_value=(self.frame, full)), \
             patch("rescue_bogu.play.ScreenControls") as controls:
            controls.return_value.matches.return_value = False
            controls.return_value.read_multiplier.return_value = 1
            self.assertEqual(run(args, log=Mock()), 0)
            self.assertEqual(list(self.root.iterdir()), [])
            window.click.assert_not_called()
            args.play = True
            args.replay_settings = ReplaySettings(False, self.root / "off")
            with patch("rescue_bogu.play.snapshot") as final, patch("rescue_bogu.records.snapshot") as before:
                self.assertEqual(run(args, log=Mock()), 0)
                final.assert_not_called()
                before.assert_not_called()
                self.assertEqual(list(self.root.iterdir()), [])
            args.replay_settings = ReplaySettings()
            self.assertEqual(run(args, log=Mock()), 0)
        files = list(self.root.glob("*.html"))
        self.assertEqual(len(files), 2)
        for path in files:
            data = embedded(path)
            self.assertEqual(data["result"], "胜利")
            self.assertEqual(data["steps"][0]["after"], list(range(7)))
            self.assertEqual(data["summary"]["wins"], [0])
            self.assertEqual(len(data["final"]["rescued"]), 49)
