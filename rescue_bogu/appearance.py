"""Per-window colours and Windows app-mode preferences for the control panel."""

import ctypes
import sys
from tkinter import ttk

from .records import preferences_path


MODES = {"system": "跟随系统", "light": "浅色", "dark": "深色"}
LIGHT = dict(
    bg="#EDF2F8", paper="#FFFFFF", ink="#152945", muted="#536B86", line="#DBE4F0",
    field="#F5F8FC", accent="#185EE3", primary="#185EE3", pressed="#134DC2", on_primary="#FFFFFF",
    soft="#EAF1FF", hover="#DCE8FF", inactive="#EDF2F8", selection="#CFE3FF",
    disabled="#F0F3F7", dim="#8291A4", danger="#BD284A", danger_bg="#FFE8ED", danger_hover="#FFD3DC",
    banner="#102644", tooltip="#102644", clock="#697E97", scroll="#BCCCE0",
    success="#007D6A", analysis="#7252BE", warning="#AD5D00",
)
DARK = dict(
    bg="#0E1521", paper="#192434", ink="#E8EFF9", muted="#A9BBD0", line="#314258",
    field="#111C2B", accent="#8BB8FF", primary="#346AE3", pressed="#275BC9", on_primary="#FFFFFF",
    soft="#213958", hover="#2B466D", inactive="#253347", selection="#32537B",
    disabled="#202E40", dim="#869BB2", danger="#FFA3B1", danger_bg="#492738", danger_hover="#653149",
    banner="#111F33", tooltip="#324863", clock="#93A8C2", scroll="#475D78",
    success="#56DCC2", analysis="#BEAAFF", warning="#FFBE79",
)


def system_theme():
    if sys.platform == "win32":
        import winreg
        try:
            key = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as settings:
                light, _ = winreg.QueryValueEx(settings, "AppsUseLightTheme")
                return "light" if light else "dark"
        except OSError:
            pass
    return "light"


def load_mode():
    try:
        mode = preferences_path().with_name("theme.txt").read_text("utf-8").strip()
        return mode if mode in MODES else "system"
    except (OSError, UnicodeError):
        return "system"


def save_mode(mode):
    path = preferences_path().with_name("theme.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mode, encoding="utf-8")


def title_bar(root, dark):
    if sys.platform == "win32":
        try:
            hwnd = ctypes.c_void_p(int(root.wm_frame(), 0))
            flag = ctypes.c_int(dark)
            for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE, including older Windows 10
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(flag), 4) == 0:
                    break
        except (AttributeError, OSError, ValueError):
            pass


def themed(factory, parent, **kwargs):
    """Retain the semantic colour roles so switching keeps focus, selection and history."""
    roles = {k: v for k, v in kwargs.items() if k in (
        "bg", "fg", "activebackground", "activeforeground", "disabledforeground",
        "selectcolor", "selectbackground", "selectforeground", "readonlybackground",
    )}
    palette = parent.winfo_toplevel().palette
    kwargs.update({k: palette[v] for k, v in roles.items()})
    widget = factory(parent, **kwargs)
    widget.color_roles = roles
    return widget


def recolor(widget, palette):
    if hasattr(widget, "color_roles"):
        widget.configure(**{k: palette[v] for k, v in widget.color_roles.items()})
    if hasattr(widget, "paint_theme"):
        widget.paint_theme(palette)
    for child in widget.winfo_children():
        recolor(child, palette)


def style_fields(root):
    p = root.palette
    style = ttk.Style(root)
    for name in ("TCombobox", "TSpinbox"):
        style.configure(name, padding=7, arrowsize=14, bordercolor=p["line"], foreground=p["ink"],
                        fieldbackground=p["field"], background=p["inactive"], arrowcolor=p["muted"],
                        lightcolor=p["line"], darkcolor=p["line"], insertcolor=p["ink"])
        style.map(name, fieldbackground=[("disabled", p["disabled"]), ("readonly", p["field"])],
                  background=[("active", p["hover"])], foreground=[("disabled", p["dim"])],
                  selectbackground=[("readonly", p["field"]), ("focus", p["selection"])],
                  selectforeground=[("!disabled", p["ink"])], bordercolor=[("focus", p["accent"])])
    style.configure("Vertical.TScrollbar", arrowsize=11, troughcolor=p["paper"], arrowcolor=p["muted"],
                    background=p["scroll"], lightcolor=p["scroll"], darkcolor=p["scroll"],
                    bordercolor=p["paper"], borderwidth=0, gripcount=0)
    style.map("Vertical.TScrollbar", background=[("active", p["muted"])])
    for key, role in (("background", "field"), ("foreground", "ink"),
                      ("selectBackground", "primary"), ("selectForeground", "on_primary")):
        root.option_add("*TCombobox*Listbox." + key, p[role])
