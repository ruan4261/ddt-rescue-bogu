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
                self.assertEqual(p.ten_box.winfo_rooty(), p.strategy_box.winfo_rooty())
                self.assertLess(p.strategy_box.winfo_rooty() + p.strategy_box.winfo_height(),
                                p.play.winfo_rooty())
                for bar in (p.ten_box, p.strategy_box):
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
