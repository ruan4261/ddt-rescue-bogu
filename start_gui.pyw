"""Launch the control panel without a console, including from Explorer."""
from pathlib import Path
import ctypes
import os
import subprocess
import sys
import traceback


def launch():
    if getattr(sys, "frozen", False):
        from rescue_bogu.gui import main
        if sys.argv[1:] == ["--self-test"]:
            import tkinter as tk
            from rescue_bogu.gui import ControlPanel
            from rescue_bogu.records import directories, template
            from rescue_bogu.screen_controls import ScreenControls
            from rescue_bogu.target_images import load_target_images
            from rescue_bogu.vision import GameVision
            GameVision()
            ScreenControls()
            load_target_images()
            if "@@JSON@@" not in template() or directories()[0].parent != Path(sys.executable).parent:
                raise RuntimeError("复盘页或保存路径异常")
            root = tk.Tk()
            root.withdraw()
            panel = ControlPanel(root)
            root.update()
            panel.close()
            return
        main()
        return
    folder = Path(__file__).resolve().parent
    pythonw = folder / ".venv" / "Scripts" / "pythonw.exe"
    if pythonw.exists() and Path(sys.executable).absolute() != pythonw:
        subprocess.Popen([str(pythonw), str(Path(__file__).resolve())], cwd=folder)
        return
    os.chdir(folder)
    from rescue_bogu.gui import main
    main()


if __name__ == "__main__":
    try:
        launch()
    except Exception:
        if sys.argv[1:] == ["--self-test"]:
            raise SystemExit(1)
        ctypes.windll.user32.MessageBoxW(None, traceback.format_exc(), "解救啵咕启动失败", 0x10)
        raise SystemExit(1)
