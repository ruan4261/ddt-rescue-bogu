import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "win32", "Windows control panel")
class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tkinter as tk
        from rescue_bogu.gui import ControlPanel

        cls.root = tk.Tk()
        cls.root.attributes("-alpha", 0)
        cls.addClassCleanup(cls.root.destroy)
        with patch("rescue_bogu.gui.list_visible_windows", return_value=[]):
            cls.panel = ControlPanel(cls.root)
        cls.root.update()

    def test_options_and_actions_remain_separate(self):
        p = self.panel
        for size in ("660x640", "880x810", "1280x850"):
            with self.subTest(size=size):
                self.root.geometry(size)
                self.root.update()
                self.assertLess(p.ten_box.winfo_rooty() + p.ten_box.winfo_height(),
                                p.algorithm_box.winfo_rooty())
                self.assertEqual(p.algorithm_box.winfo_rooty(), p.strategy_box.winfo_rooty())
                self.assertLess(p.coefficient.winfo_rooty() + p.coefficient.winfo_height(),
                                p.play.winfo_rooty())
                self.assertGreaterEqual(p.view.winfo_height(), 24)
                for bar in (p.ten_box, p.strategy_box, p.algorithm_box):
                    for button in bar.buttons.values():
                        self.assertGreaterEqual(button.winfo_width(), 76)
                help_icon = p.strategy_help
                help_icon.event_generate("<Enter>")
                self.root.update()
                tip = help_icon.tip
                self.assertTrue(tip.winfo_ismapped())
                self.assertGreaterEqual(tip.winfo_x(), 0)
                self.assertLessEqual(tip.winfo_x() + tip.winfo_width(), self.root.winfo_width())
                self.assertLess(tip.winfo_rooty() + tip.winfo_height(), help_icon.winfo_rooty())
                self.assertEqual(tip.cget("text"), "默认开启激进算法。强烈建议在十倍解救时使用该算法"
                                 "（每次开启十倍解救会获赠100次免费步数，并可继承到后续任意对局）。")
                help_icon.event_generate("<Leave>")
                self.root.update()
                self.assertFalse(tip.winfo_ismapped())

    def test_version_and_links_stay_visible_and_do_not_end_play(self):
        from rescue_bogu import __version__
        from rescue_bogu.updates import REPO_URL, UpdateStatus

        p = self.panel
        self.root.geometry("660x640")
        url = REPO_URL + "/releases/tag/v2.0.0"
        p.events.put(("update", UpdateStatus("有更新可用 · v2.0.0", url)))
        with patch.object(p, "busy") as busy, patch.object(self.root, "after"):
            p.poll()
            busy.assert_not_called()
        self.root.update()
        self.assertEqual(p.version_label.cget("text"), "v" + __version__)
        self.assertIn("有更新可用", p.update_label.cget("text"))
        for widget in (p.bug_link, p.repo_link, p.version_label, p.update_label):
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreaterEqual(widget.winfo_width(), widget.winfo_reqwidth())
            self.assertGreater(widget.winfo_rooty(), p.view.winfo_rooty())
        with patch("rescue_bogu.gui.webbrowser.open") as opened:
            p.repo_link.invoke()
            opened.assert_called_once_with(REPO_URL)
            p.update_label.invoke()
            opened.assert_called_with(url)

    def test_bug_guide_link_with_offline_status_at_minimum_width(self):
        from rescue_bogu.updates import REPO_URL, UpdateStatus

        p = self.panel
        self.root.geometry("660x640")
        p.events.put(("update", UpdateStatus("检查更新失败")))
        with patch.object(self.root, "after"):
            p.poll()
        self.root.update()
        self.assertEqual(p.update_label.cget("text"), "检查更新失败")
        for widget in (p.version_label, p.update_label, p.repo_link, p.bug_link):
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreaterEqual(widget.winfo_width(), widget.winfo_reqwidth())
        with patch("rescue_bogu.gui.webbrowser.open") as opened:
            p.bug_link.invoke()
            opened.assert_called_once_with(f"{REPO_URL}/blob/main/BUG_REPORT.md")

    def test_algorithm_tuning_and_lock(self):
        p = self.panel
        self.addCleanup(p.reset_search)
        self.addCleanup(p.busy, False)
        p.windows = {"test": SimpleNamespace(title="test", pid=123, hwnd=456)}
        p.combo.set("test")
        p.algorithm_box.buttons["hybrid"].invoke()
        p.adaptive_box.invoke()
        with patch("rescue_bogu.gui.threading.Thread") as thread:
            for bad in ("", "0.499", "1", "nan", "abc"):
                p.discount.set(bad)
                p.launch(True)
                thread.assert_not_called()
            p.discount.set("0.935")
            for play in (False, True):
                p.launch(play)
                args, = thread.call_args.kwargs["args"]
                self.assertEqual((args.algorithm, args.discount, args.adaptive), ("hybrid", .935, True))
                self.assertTrue(p.coefficient.instate(["disabled"]))
                p.reset_algorithm.invoke()
                p.algorithm_box.buttons["fast"].invoke()
                p.adaptive_box.invoke()
                self.assertEqual(p.algorithm.get(), "hybrid")
                self.assertTrue(p.adaptive.get())
                p.busy(False)
        p.strategy.set("conservative")
        self.assertTrue(p.coefficient.instate(["disabled"]))
        p.reset_algorithm.invoke()
        self.assertEqual((p.algorithm.get(), p.discount.get(), p.adaptive.get()), ("fast", "0.88", False))
        self.assertFalse(p.coefficient.instate(["disabled"]))

    def test_selected_strategy_reaches_preview_and_play(self):
        p = self.panel
        p.windows = {"test": SimpleNamespace(title="test", pid=123, hwnd=456)}
        p.combo.set("test")
        p.rounds.set("3")
        self.assertFalse(p.tenfold.get())
        self.assertEqual(p.strategy.get(), "aggressive")
        p.ten_box.buttons[True].invoke()
        p.strategy_box.buttons["conservative"].invoke()
        for play in (False, True):
            with patch("rescue_bogu.gui.threading.Thread") as thread:
                p.launch(play)
                thread.return_value.start.assert_called_once()
                args, = thread.call_args.kwargs["args"]
                self.assertEqual(args.strategy, "conservative")
                self.assertEqual(args.rounds, 3)
                self.assertEqual(args.tenfold, play)
                self.assertEqual(args.play, play)
                p.strategy_box.buttons["aggressive"].invoke()
                p.ten_box.buttons[False].invoke()
                self.assertEqual(p.strategy.get(), "conservative")
                self.assertTrue(p.tenfold.get())
                self.assertTrue(p.cancel.enabled)
                p.busy(False)
        p.ten_box.buttons[False].invoke()
        p.strategy_box.buttons["aggressive"].invoke()
        self.assertFalse(p.tenfold.get())
        self.assertEqual(p.strategy.get(), "aggressive")
