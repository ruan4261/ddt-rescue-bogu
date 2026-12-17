"""Single-window desktop console for Rescue Bogu."""
from __future__ import annotations

from argparse import Namespace
from collections import deque
from datetime import datetime
import os
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from . import __version__
from .desktop import list_visible_windows
from .play import MultiplierMismatch, run
from . import appearance
from .appearance import themed
from .planner import (ALGORITHMS, DEFAULT_ALGORITHM, DEFAULT_STRATEGY, EARLY_DISCOUNT,
                      PlannerConfig, SearchCancelled, STRATEGIES)
from .records import ReplaySettings
from .screen_controls import SecondaryPasswordRequired
from .target_images import load_target_images, target_labels
from .updates import REPO_URL, check_update

FONT = "Microsoft YaHei UI"
BUG_GUIDE_URL = f"{REPO_URL}/blob/main/BUG_REPORT.md"
STRATEGY_HELP = (
    "默认偏保守，优先降低平均步数。偏激进更看重早通关，可在十倍解救时尝试"
    "（每次开启十倍解救会获赠100次免费步数，并可继承到后续任意对局）。"
)
ALGORITHM_HINTS = {
    "fast": "三步前瞻后模拟至通关",
    "rollout": "直接模拟，减少预计算",
    "hybrid": "精算后两步胜率，再模拟至通关",
}
TUNING_HELP = (
    "偏激进按早胜分排名，系数越低越看重早通关，越接近 1 越看重平均步数。"
    "偏保守直接比较平均步数。\n\n"
    "智能加深会在候选接近时分析到第 4 步，仍难区分时再尝试第 5 步。"
    "精算混合只对接下来两次提示精算，最终仍按所选策略排名。"
)
LOG_COLORS = {
    "系统": "muted", "识别": "muted", "建议": "accent", "解救": "success",
    "通关": "success", "分析": "analysis", "提醒": "warning", "异常": "danger",
}
ACTIVE = ("primary", "pressed", "on_primary")
INACTIVE = ("inactive", "hover", "muted")


def font(size=13, bold=False):
    return (FONT, -size, "bold" if bold else "normal")


def category(text):
    if text.startswith("建议"):
        return "建议"
    if text.startswith("识别"):
        return "识别"
    if text.startswith("解救成功"):
        return "解救"
    if text.startswith("通关确认"):
        return "通关"
    if text.startswith("国王提示") or "排除 (" in text:
        return "分析"
    if any(word in text for word in ("重置", "已停止", "已变化", "点券", "保存失败", "更新失败")):
        return "提醒"
    return "系统"


def rounded(c, x, y, w, h, radius, color):
    r = min(radius, w / 2, h / 2)
    return c.create_polygon(x+r,y, x+w-r,y, x+w,y, x+w,y+r, x+w,y+h-r,
                     x+w,y+h, x+w-r,y+h, x+r,y+h, x,y+h, x,y+h-r,
                     x,y+r, x,y, smooth=True, splinesteps=20, fill=color)


class Button(tk.Canvas):
    def __init__(self, parent, label, command, width=92, height=36,
                 colors=("soft", "hover", "accent"), *, size=13):
        super().__init__(parent, width=width, height=height, bd=0, highlightthickness=0,
                         bg=parent.winfo_toplevel().palette["paper"], takefocus=True)
        self.command, self.label, self.colors = command, label, colors
        self.size = size
        self.enabled = True
        self.locked = False
        self.hover = False
        self.bind("<Configure>", self.draw)
        self.bind("<Enter>", lambda e: self.highlight(True))
        self.bind("<Leave>", lambda e: self.highlight(False))
        self.bind("<FocusIn>", self.draw)
        self.bind("<FocusOut>", self.draw)
        self.bind("<ButtonRelease-1>", lambda e: self.invoke() if self.hover else None)
        self.bind("<Return>", lambda e: self.invoke())
        self.bind("<space>", lambda e: self.invoke())

    def paint_theme(self, palette):
        self.configure(bg=palette["paper"])
        self.draw()

    def invoke(self):
        if self.enabled and not self.locked:
            self.command()

    def highlight(self, value):
        self.hover = value
        self.draw()

    def draw(self, event=None):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        palette = self.winfo_toplevel().palette
        roles = self.colors if self.enabled else ("disabled", "disabled", "dim")
        base, hover, fg = (palette[k] for k in roles)
        interactive = self.enabled and not self.locked
        self.configure(cursor="hand2" if interactive else "", takefocus=interactive)
        if self.tk.call("focus") == str(self):
            rounded(self, 0, 0, w, h, 10, "#70B1FE")
        rounded(self, 2, 2, w-4, h-4, 8, hover if self.hover and interactive else base)
        self.create_text(w/2, h/2, text=self.label, font=font(self.size, True), fill=fg)


class ThemeButton(Button):
    def __init__(self, parent, mode, variable):
        self.mode = mode
        self.variable = variable
        super().__init__(parent, appearance.MODES[mode], lambda: variable.set(mode),
                         100 if mode == "system" else 72, 36)
        self.paint_theme(parent.winfo_toplevel().palette)

    def paint_theme(self, palette):
        self.configure(bg=palette["banner"])
        self.draw()

    def draw(self, event=None):
        self.delete("all")
        active = self.variable.get() == self.mode
        self.configure(cursor="hand2")
        bg = "#DDEBFF" if active else "#294B73" if self.hover else "#1D3655"
        fg = "#173D76" if active else "#D2E1F6"
        if self.tk.call("focus") == str(self):
            rounded(self, 0, 0, self.winfo_width(), 36, 10, "#70B1FE")
        rounded(self, 2, 2, self.winfo_width()-4, 32, 8, bg)
        x, y = 20, 18
        if self.mode == "system":
            self.create_rectangle(x-7, y-6, x+7, y+3, outline=fg)
            self.create_line(x, y+3, x, y+6, fill=fg)
            self.create_line(x-4, y+6, x+5, y+6, fill=fg)
        elif self.mode == "light":
            self.create_oval(x-4, y-4, x+4, y+4, outline=fg)
            for i in range(8):
                dx, dy = math.cos(i*math.pi/4), math.sin(i*math.pi/4)
                self.create_line(x+6*dx, y+6*dy, x+8*dx, y+8*dy, fill=fg)
        else:
            self.create_oval(x-7, y-7, x+7, y+7, fill=fg, outline="")
            self.create_oval(x-3, y-9, x+9, y+3, fill=bg, outline="")
        self.create_text(33, 18, text=self.label, anchor="w", fill=fg, font=font(13, active))


class ChoiceBar(tk.Frame):
    """Keep both choices visible, including the selection while a task runs."""

    def __init__(self, parent, variable, choices, *, size=16, height=44):
        super().__init__(parent, bg=parent.winfo_toplevel().palette["paper"])
        self.color_roles = {"bg": "paper"}
        self.variable = variable
        self.buttons = {}
        for col, (value, label) in enumerate(choices.items()):
            self.columnconfigure(col, weight=1, uniform="choices")
            button = Button(self, label, lambda v=value: variable.set(v), 76, height, size=size)
            button.grid(row=0, column=col, sticky="ew")
            self.buttons[value] = button
        variable.trace_add("write", self.refresh)
        self.refresh()

    def refresh(self, *_):
        for value, button in self.buttons.items():
            if value == self.variable.get():
                button.colors = ACTIVE
            else:
                button.colors = INACTIVE
            button.draw()

    def lock(self, locked):
        for button in self.buttons.values():
            button.locked = locked
            button.draw()


class StrategyHelp(tk.Canvas):
    def __init__(self, parent, text=STRATEGY_HELP):
        super().__init__(parent, width=24, height=24, bg=parent.winfo_toplevel().palette["paper"], bd=0,
                         highlightthickness=0, cursor="question_arrow", takefocus=True)
        self.circle = self.create_oval(2, 2, 22, 22, outline="")
        self.mark = self.create_text(12, 12, text="?", font=font(15, True))
        self.paint_theme(self.winfo_toplevel().palette)
        self.tip = themed(tk.Label, self.winfo_toplevel(), text=text, wraplength=340,
                            font=font(14), justify="left", padx=15, pady=11, bg="tooltip", fg="on_primary")
        for event in ("<Enter>", "<FocusIn>"):
            self.bind(event, self.show)
        for event in ("<Leave>", "<FocusOut>", "<Escape>", "<Unmap>"):
            self.bind(event, self.hide)

    def paint_theme(self, palette):
        self.configure(bg=palette["paper"])
        self.itemconfigure(self.circle, fill=palette["soft"], outline=palette["accent"])
        self.itemconfigure(self.mark, fill=palette["accent"])

    def show(self, event=None):
        # Keep the hint in the console so it never activates another window.
        self.itemconfigure(self.circle, fill=self.winfo_toplevel().palette["selection"])
        left = self.winfo_rootx() - self.winfo_toplevel().winfo_rootx()
        self.tip.place(in_=self, x=max(48, self.tip.winfo_reqwidth() - left + 6), y=-6, anchor="se")
        self.tip.lift()

    def hide(self, event=None):
        self.itemconfigure(self.circle, fill=self.winfo_toplevel().palette["soft"])
        self.tip.place_forget()


class ControlPanel:
    def __init__(self, root):
        self.root = root
        root.title("解救啵咕  ·  控制台")
        self.theme = tk.StringVar(value=appearance.load_mode())
        self.applied_theme = self.resolve_theme()
        root.palette = appearance.DARK if self.applied_theme == "dark" else appearance.LIGHT
        root.configure(bg=root.palette["bg"])
        root.geometry(f"880x{min(810, max(640, root.winfo_screenheight()-100))}")
        root.minsize(660, 640)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.events = queue.Queue()
        self.running = False
        self.stop = threading.Event()
        self.windows = {}
        self.history = deque(maxlen=1200)
        self.metrics = {}
        self.status = tk.StringVar(value="准备就绪")
        self.rounds = tk.StringVar(value="1")
        self.tenfold = tk.BooleanVar(value=False)
        self.strategy = tk.StringVar(value=DEFAULT_STRATEGY)
        self.algorithm = tk.StringVar(value=DEFAULT_ALGORITHM)
        self.discount = tk.StringVar(value=str(EARLY_DISCOUNT))
        self.adaptive = tk.BooleanVar(value=True)
        self.cards = []
        self.replay = ReplaySettings.load()
        self.filter = tk.StringVar(value="全部")
        self.setup_style()
        self.header()
        self.settings()
        self.algorithm_settings()
        self.script_controls()
        self.replay_options()
        self.summary()
        self.status_bar()
        self.logs()
        root.bind("<Configure>", self.compact_layout, add="+")
        self.refresh()
        root.after(60, self.poll)
        self.theme.trace_add("write", self.change_theme)
        root.after_idle(self.update_title_bar)
        root.after(1500, self.follow_system)

    def setup_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        appearance.style_fields(self.root)
        self.root.option_add("*TCombobox*Listbox.font", font())

    def resolve_theme(self):
        mode = self.theme.get()
        return appearance.system_theme() if mode == "system" else mode

    def update_title_bar(self):
        appearance.title_bar(self.root, self.applied_theme == "dark")

    def apply_theme(self):
        self.applied_theme = self.resolve_theme()
        palette = appearance.DARK if self.applied_theme == "dark" else appearance.LIGHT
        self.root.palette = palette
        self.root.configure(bg=palette["bg"])
        appearance.recolor(self.root, palette)
        for canvas in self.cards:
            canvas.itemconfigure("surface", fill=palette["paper"])
        appearance.style_fields(self.root)
        self.log_styles()
        self.update_title_bar()

    def change_theme(self, *_):
        self.apply_theme()
        try:
            appearance.save_mode(self.theme.get())
        except OSError:
            self.log("无法保存外观设置，当前窗口仍会使用所选主题。", "提醒")

    def follow_system(self):
        if self.theme.get() == "system" and self.resolve_theme() != self.applied_theme:
            self.apply_theme()
        self.root.after(1500, self.follow_system)

    def header(self):
        bar = themed(tk.Canvas, self.root, height=76, bg="banner", highlightthickness=0)
        self.banner = bar
        bar.pack(fill="x")
        def paint(e):
            bar.delete("art")
            for pts, color in [
                ((25,28,45,15,65,28,45,39), "#A2F6FF"),
                ((25,28,45,39,45,61,25,49), "#3BC6E5"),
                ((65,28,45,39,45,61,65,49), "#3487FF"),
                ((25,28,45,15,45,39), "#63DFEE"),
                ((45,39,65,28,65,49), "#58ADFF"),
            ]:
                bar.create_polygon(*pts, fill=color, tags="art")
            bar.create_text(81, 37, anchor="w", text="解救啵咕", fill="white", font=font(23, True), tags="art")
            if e.width >= 800:
                bar.create_text(190, 39, anchor="w", text="自动游玩控制台", fill="#AFC8E7", font=font(13), tags="art")
            self.badge.place(x=308 if e.width >= 800 else 190, rely=.5, anchor="w")
            bar.move("art", 0, (e.height - 76) / 2)
        bar.bind("<Configure>", paint)
        self.badge = tk.Label(bar, textvariable=self.status, font=font(13, True),
                              bg="#1C4160", fg="#74EDD7", padx=12, pady=5)
        switch = themed(tk.Frame, bar, bg="banner")
        switch.place(relx=1, x=-18, rely=.5, anchor="e")
        self.theme_buttons = {}
        for mode in appearance.MODES:
            button = ThemeButton(switch, mode, self.theme)
            button.pack(side="left")
            self.theme_buttons[mode] = button

    def card(self, height=0):
        expand = not height
        canvas = themed(tk.Canvas, self.root, bg="bg", highlightthickness=0, height=height)
        self.cards.append(canvas)
        canvas.pack(fill="both" if expand else "x", expand=expand, padx=18, pady=(10, 0))
        panel = themed(tk.Frame, canvas, bg="paper")
        item = canvas.create_window(12, 10, window=panel, anchor="nw")
        def layout(e):
            canvas.delete("surface")
            surface = rounded(canvas, 0, 0, e.width, e.height, 14, self.root.palette["paper"])
            canvas.addtag_withtag("surface", surface)
            canvas.tag_lower("surface")
            canvas.itemconfigure(item, width=max(1, e.width-24), height=max(1, e.height-20))
        canvas.bind("<Configure>", layout)
        return panel

    def compact_layout(self, event):
        if event.widget is not self.root:
            return
        compact = event.height < 725
        if getattr(self, "_compact", None) == compact:
            return
        self._compact = compact
        self.banner.configure(height=52 if compact else 76)
        for canvas in self.cards:
            canvas.pack_configure(pady=(4 if compact else 10, 0))
        self.view.configure(pady=2 if compact else 10)

    def settings(self):
        box = self.card(90)
        for col, (label, weight) in enumerate((("游戏窗口", 46), ("目标通关局数", 19), ("十倍解救", 35))):
            box.columnconfigure(col, weight=weight, uniform="game")
            themed(tk.Label, box, text=label, font=font(15, True), fg="ink", bg="paper", bd=0).grid(
                row=0, column=col, sticky="w" if col == 0 else "", padx=6, pady=(0, 3))
        window = themed(tk.Frame, box, bg="paper")
        window.grid(row=1, column=0, sticky="ew", padx=5)
        self.reload = Button(window, "刷新", self.refresh, 60, 38, size=14)
        self.reload.pack(side="right", padx=(8, 0))
        self.combo = ttk.Combobox(window, state="readonly", font=font(14), width=1)
        self.combo.pack(side="left", fill="x", expand=True)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.reset_metrics())
        self.spin = ttk.Spinbox(box, from_=1, to=50, width=4, justify="center",
                                textvariable=self.rounds, font=font(18, True))
        self.spin.grid(row=1, column=1, sticky="ew", padx=10)
        self.ten_box = ChoiceBar(box, self.tenfold, {False: "关闭", True: "开启 ×10"})
        self.ten_box.grid(row=1, column=2, sticky="ew", padx=6)

    def algorithm_settings(self):
        box = self.card(126)
        for col, (title, weight) in enumerate((("求解算法", 63), ("评分策略", 37))):
            box.columnconfigure(col, weight=weight, uniform="algorithms")
            heading = themed(tk.Frame, box, bg="paper")
            heading.grid(row=0, column=col, sticky="w", padx=6)
            themed(tk.Label, heading, text=title, font=font(15, True), fg="ink", bg="paper", bd=0).pack(side="left")
            if col == 0:
                self.algorithm_hint = themed(tk.Label, heading, font=font(12), fg="muted", bg="paper")
                self.algorithm_hint.pack(side="left", padx=8)
            else:
                self.strategy_help = StrategyHelp(heading)
                self.strategy_help.pack(side="left", padx=4)
        self.algorithm_box = ChoiceBar(box, self.algorithm, ALGORITHMS, size=14, height=40)
        self.algorithm_box.grid(row=1, column=0, sticky="ew", padx=4)
        self.strategy_box = ChoiceBar(box, self.strategy, STRATEGIES, size=14, height=40)
        self.strategy_box.grid(row=1, column=1, sticky="ew", padx=4)
        row = themed(tk.Frame, box, bg="paper")
        row.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6, pady=(4, 0))
        themed(tk.Label, row, text="早胜系数", font=font(13, True), bg="paper", fg="ink").pack(side="left")
        self.coefficient = ttk.Spinbox(row, from_=0.5, to=0.999, increment=0.01, format="%.3f", width=6,
                                       textvariable=self.discount, justify="center", font=font(14))
        self.coefficient.pack(side="left", padx=(6, 4))
        self.coefficient_hint = themed(tk.Label, row, font=font(12), fg="muted", bg="paper")
        self.coefficient_hint.pack(side="left", padx=(0, 14))
        self.adaptive_box = themed(tk.Checkbutton, row, text="智能加深", variable=self.adaptive,
                                           font=font(14, True), bg="paper", fg="ink", activeforeground="accent",
                                           activebackground="paper", selectcolor="field", disabledforeground="dim")
        self.adaptive_box.pack(side="left")
        self.tuning_help = StrategyHelp(row, TUNING_HELP)
        self.tuning_help.pack(side="left", padx=3)
        self.reset_algorithm = Button(row, "恢复默认", self.reset_search, 86, 34)
        self.reset_algorithm.pack(side="right")
        self.algorithm.trace_add("write", self.update_search)
        self.strategy.trace_add("write", self.update_search)
        self.update_search()

    def update_search(self, *_):
        self.algorithm_hint.configure(text=ALGORITHM_HINTS[self.algorithm.get()])
        enabled = not self.running and self.strategy.get() == "aggressive"
        self.coefficient_hint.configure(text="越低越激进" if self.strategy.get() == "aggressive" else "按平均步数")
        self.coefficient.configure(state="normal" if enabled else "disabled")

    def reset_search(self):
        self.algorithm.set(DEFAULT_ALGORITHM)
        self.strategy.set(DEFAULT_STRATEGY)
        self.discount.set(str(EARLY_DISCOUNT))
        self.adaptive.set(True)

    def script_controls(self):
        box = self.card(68)
        themed(tk.Label, box, text="脚本控制", font=font(15, True), fg="ink", bg="paper").grid(
            row=0, column=0, padx=(5, 12))
        self.preview = Button(box, "预览下一步", lambda: self.launch(False), 110, 48, size=16)
        self.play = Button(box, "▶   自动游玩", lambda: self.launch(True), 132, 48,
                           ACTIVE, size=16)
        self.cancel = Button(box, "■   停止", self.request_stop, 90, 48,
                             ("danger_bg", "danger_hover", "danger"), size=16)
        self.cancel.enabled = False
        for col, button in enumerate((self.preview, self.play, self.cancel), 1):
            box.columnconfigure(col, weight=1, uniform="actions")
            button.grid(row=0, column=col, sticky="ew", padx=4)

    def replay_options(self):
        box = self.card(70)
        box.columnconfigure(2, weight=1)
        self.save_tab = Button(box, "保存复盘文件", lambda: self.set_saving(True), 116, 42)
        self.skip_tab = Button(box, "不保存", lambda: self.set_saving(False), 70, 42)
        self.save_tab.grid(row=0, column=0, padx=(2, 0), pady=4)
        self.skip_tab.grid(row=0, column=1)
        path_box = themed(tk.Frame, box, bg="paper")
        path_box.grid(row=0, column=2, sticky="ew", padx=(12, 8))
        self.path_title = themed(tk.Label, path_box, text="保存位置", bg="paper", fg="muted", font=font(12, True))
        self.path_title.pack(anchor="w")
        self.path_text = tk.StringVar()
        self.path_field = themed(tk.Entry, path_box, textvariable=self.path_text, state="readonly",
                                   readonlybackground="paper", fg="ink", relief="flat", width=1,
                                   font=font(13), selectbackground="selection", selectforeground="ink")
        self.path_field.pack(fill="x", pady=(2, 0))
        self.path_field.bind("<Double-Button-1>", self.open_records)
        self.choose_btn = Button(box, "更改路径", self.choose_folder, 82)
        self.choose_btn.grid(row=0, column=3)
        self.open_btn = Button(box, "打开", self.open_records, 56)
        self.open_btn.grid(row=0, column=4)
        self.default_btn = Button(box, "恢复默认", lambda: self.change_folder(None), 76, 36,
                                  ("paper", "bg", "muted"))
        self.default_btn.grid(row=0, column=5)
        self.set_records(self.replay.location)
        self.draw_tabs()

    def draw_tabs(self):
        for tab, active in ((self.save_tab, self.replay.enabled), (self.skip_tab, not self.replay.enabled)):
            tab.colors = ACTIVE if active else INACTIVE
            tab.draw()

    def set_saving(self, enabled):
        if self.running or self.replay.enabled == enabled:
            return
        self.replay = ReplaySettings(enabled, self.replay.folder)
        self.draw_tabs()
        self.persist_replay()
        self.log("已开启复盘保存。" if enabled else "已关闭复盘保存，已有文件保持不变。")

    def persist_replay(self):
        try:
            self.replay.save()
        except OSError as exc:
            self.log(f"复盘设置仅本次生效，无法记住设置。{exc}", "提醒")

    def choose_folder(self):
        if self.running:
            return
        start = self.record_dir if self.record_dir.is_dir() else self.record_dir.parent
        path = filedialog.askdirectory(parent=self.root, title="选择复盘文件保存位置", initialdir=str(start))
        if path:
            self.change_folder(Path(path))

    def change_folder(self, folder):
        if self.running:
            return
        self.replay = ReplaySettings(self.replay.enabled, folder)
        self.set_records(self.replay.location)
        self.persist_replay()
        self.log(f"复盘保存位置已更新为 {self.record_dir}")

    def summary(self):
        box = self.card(82)
        for i, (key, text) in enumerate([("round","已通关 / 目标"), ("step","本局操作"), ("cleared","已去冰"),
                                         ("hint","解救提示"), ("position","建议落点"), ("target","格子类型")]):
            box.columnconfigure(i, weight=1, uniform="stats")
            cell = themed(tk.Frame, box, bg="paper")
            cell.grid(row=0, column=i, sticky="ew", pady=3)
            if i:
                themed(tk.Frame, cell, bg="line", width=1).pack(side="left", fill="y", pady=4)
            themed(tk.Label, cell, text=text, font=font(12), fg="muted", bg="paper").pack()
            var = self.metrics[key] = tk.StringVar(value="—")
            themed(tk.Label, cell, textvariable=var, font=font(17, True), bg="paper",
                     fg="accent" if key in ("hint","position") else "ink").pack(pady=(4, 0))

    def reset_metrics(self):
        for value in self.metrics.values():
            value.set("—")

    def logs(self):
        box = self.card()
        bar = themed(tk.Frame, box, bg="paper")
        bar.pack(fill="x", padx=5, pady=(0, 7))
        themed(tk.Label, bar, text="运行日志", font=font(16, True), fg="ink", bg="paper").pack(side="left", padx=(0,16))
        for label in ("全部", "关键", "异常"):
            themed(tk.Radiobutton, bar, text=label, indicatoron=False, value=label, variable=self.filter,
                           command=self.render, fg="accent", bg="paper", font=font(12, True),
                           selectcolor="soft", activebackground="hover", activeforeground="ink", bd=0, padx=11,
                           pady=5, cursor="hand2", highlightthickness=0).pack(side="left")
        Button(bar, "清空", self.clear, 60, 32, ("paper", "bg", "muted")).pack(side="right")
        self.copy_btn = Button(bar, "复制日志", self.copy, 86, 32)
        self.copy_btn.pack(side="right")
        themed(tk.Frame, box, bg="line", height=1).pack(fill="x", padx=5)
        scroll = ttk.Scrollbar(box)
        scroll.pack(side="right", fill="y", pady=6)
        self.view = themed(tk.Text, box, bg="paper", fg="ink", font=font(14), wrap="char", relief="flat",
                            state="disabled", padx=6, pady=10, bd=0, highlightthickness=0,
                            selectbackground="selection", spacing2=4, yscrollcommand=scroll.set,
                            height=1, width=1, tabs=(78, 130))
        self.view.pack(fill="both", expand=True, pady=(4,0))
        scroll.configure(command=self.view.yview)
        self.log_styles()

    def log_styles(self):
        self.view.tag_configure("clock", font=("Consolas", -13), foreground=self.root.palette["clock"])
        self.view.tag_configure("body", lmargin2=130)
        for kind, color in LOG_COLORS.items():
            self.view.tag_configure(kind, foreground=self.root.palette[color], font=font(13, True))

    def status_bar(self):
        bar = themed(tk.Frame, self.root, bg="bg")
        bar.pack(side="bottom", fill="x", padx=23, pady=6)
        link = dict(bg="bg", fg="accent", activebackground="bg", activeforeground="ink",
                    bd=0, highlightthickness=0, padx=0, pady=0, relief="flat",
                    cursor="hand2", font=(FONT, -12, "underline"))
        self.bug_link = themed(tk.Button, bar, text="提交 Bug", command=lambda: webbrowser.open(BUG_GUIDE_URL), **link)
        self.bug_link.pack(side="right", padx=(12, 0))
        self.repo_link = themed(tk.Button, bar, text="GitHub 仓库", command=lambda: webbrowser.open(REPO_URL), **link)
        self.repo_link.pack(side="right")
        self.update_label = themed(tk.Button, bar, text="正在检查更新…", state="disabled",
                                      disabledforeground="muted", **link)
        self.update_label.configure(cursor="", font=font(12))
        self.update_label.pack(side="right", padx=12)
        self.version_label = themed(tk.Label, bar, text=f"v{__version__}", bg="bg", fg="ink", font=font(12))
        self.version_label.pack(side="right")
        self.footer = tk.StringVar()
        themed(tk.Label, bar, textvariable=self.footer, bg="bg", fg="muted", font=font(12),
                 anchor="w").pack(side="left", fill="x", expand=True)

    def check_for_updates(self):
        def worker():
            self.events.put(("update", check_update()))

        threading.Thread(target=worker, daemon=True).start()

    def set_records(self, folder):
        self.record_dir = folder
        self.path_text.set(str(folder))
        self.path_title.configure(text="保存位置" if folder == self.replay.location else "保存位置（备用目录）")
        self.path_field.after_idle(lambda: self.path_field.xview_moveto(1))

    def open_records(self, event=None):
        try:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            os.startfile(self.record_dir)
        except OSError as exc:
            self.log(f"无法打开复盘目录，{exc}", "提醒")

    def insert(self, entry):
        stamp, kind, message = entry
        mode = self.filter.get()
        if mode == "关键" and kind in ("系统", "分析", "识别"):
            return
        if mode == "异常" and kind not in ("异常", "提醒"):
            return
        self.view.insert("end", stamp+"\t", ("clock", "body"))
        self.view.insert("end", kind+"\t", kind)
        for i, line in enumerate(message.splitlines()):
            if i:
                self.view.insert("end", "\n\t\t", "body")
            tags = ["body"]
            if kind in ("异常", "建议", "通关") and not i:
                tags.append(kind)
            self.view.insert("end", line, tags)
        self.view.insert("end", "\n\n")

    def log(self, message, kind=None):
        if len(self.history) == self.history.maxlen:
            for _ in range(200):
                self.history.popleft()
            self.render()
        entry = (datetime.now().strftime("%H:%M:%S"), kind or category(message), message.strip())
        self.history.append(entry)
        follow = self.view.yview()[1] >= .99
        self.view.configure(state="normal")
        self.insert(entry)
        self.view.configure(state="disabled")
        if follow:
            self.view.see("end")
        self.footer.set(f"最近更新  {entry[0]}     ·     {len(self.history)} 条记录")

    def render(self):
        self.view.configure(state="normal")
        self.view.delete("1.0", "end")
        for entry in self.history:
            self.insert(entry)
        self.view.configure(state="disabled")
        self.view.see("end")

    def clear(self):
        self.history.clear()
        self.render()
        self.footer.set("日志已清空")

    def copy(self):
        text = self.view.get("1.0", "end-1c").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.footer.set("已复制当前筛选的日志")

    def refresh(self):
        old = self.combo.get()
        try:
            self.windows = {w.label: w for w in list_visible_windows() if w.pid != os.getpid()}
        except Exception as exc:
            self.log(f"刷新失败。{exc}", "异常")
            return
        self.combo.configure(values=list(self.windows))
        chosen = old if old in self.windows else next(
            (key for key, w in self.windows.items() if w.title in ("萨摩耶超白", "萨摩亚超白")), "")
        self.combo.set(chosen)
        if chosen != old:
            self.reset_metrics()
        if chosen:
            self.log(f"已选中 {self.windows[chosen].title}，可预览下一步。")
        else:
            self.log("请从列表选择游戏窗口，或打开小游戏后点击刷新。", "提醒")

    def busy(self, running):
        self.running = running
        for btn in (self.preview, self.play, self.reload, self.cancel, self.choose_btn, self.default_btn,
                    self.reset_algorithm):
            btn.enabled = running if btn is self.cancel else not running
            btn.draw()
        for tab in (self.save_tab, self.skip_tab):
            tab.locked = running
            tab.draw()
        self.combo.configure(state="disabled" if running else "readonly")
        self.strategy_box.lock(running)
        self.algorithm_box.lock(running)
        self.adaptive_box.configure(state="disabled" if running else "normal")
        self.update_search()
        self.spin.configure(state="disabled" if running else "normal")
        self.ten_box.lock(running)

    def launch(self, play):
        if self.running:
            return
        try:
            w = self.windows.get(self.combo.get())
            if not w:
                raise ValueError("请选择游戏窗口。")
            n = int(self.rounds.get()) if self.rounds.get().isdecimal() else 0
            if not 1 <= n <= 50:
                raise ValueError("目标通关局数需要填写 1 到 50 的整数。")
            discount = EARLY_DISCOUNT
            if self.strategy.get() == "aggressive":
                try:
                    discount = float(self.discount.get())
                except ValueError:
                    raise ValueError("早胜系数请填写 0.5 到 0.999 之间的数字。") from None
                PlannerConfig(discount=discount)
            labels = target_labels(load_target_images())
        except (OSError, ValueError) as exc:
            self.log(str(exc), "异常")
            return
        # Browser titles may change while the selected tab is loading.
        args = Namespace(window_title=None, window_pid=w.pid, window_handle=w.hwnd,
                         play=play, rounds=n, tenfold=play and self.tenfold.get(),
                         strategy=self.strategy.get(), algorithm=self.algorithm.get(),
                         discount=discount, adaptive=self.adaptive.get(),
                         target_labels=labels, exact_planner=False, replay_settings=self.replay,
                         poll_interval=0.25, verify_timeout=2.5, startup_timeout=5.0)
        self.stop = threading.Event()
        self.busy(True)
        self.reset_metrics()
        self.filter.set("全部")
        self.render()
        self.status.set("连接窗口")
        self.badge.configure(fg="#74EDD7")
        self.log(f"开始自动游玩，目标 {n} 局。" if play else "开始预览，本次不会点击。")
        threading.Thread(target=self.worker, args=(args,), daemon=True).start()

    def worker(self, args):
        try:
            run(args, log=lambda text: self.events.put(("log", text)), stop_event=self.stop,
                on_progress=lambda data: self.events.put(("progress", data)))
            self.events.put(("done", "任务结束" if args.play else "预览完成"))
        except SearchCancelled:
            self.events.put(("done", "已停止"))
        except MultiplierMismatch as exc:
            self.events.put(("mismatch", str(exc)))
        except SecondaryPasswordRequired as exc:
            self.events.put(("locked", str(exc)))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def request_stop(self):
        self.stop.set()
        self.status.set("正在停止")
        self.cancel.enabled = False
        self.cancel.draw()

    def poll(self):
        try:
            while True:
                event, value = self.events.get_nowait()
                if event == "log":
                    self.log(value)
                elif event == "update":
                    self.update_label.configure(text=value.message)
                    if value.release_url:
                        self.update_label.configure(
                            state="normal", cursor="hand2", font=(FONT, -12, "underline"),
                            command=lambda url=value.release_url: webbrowser.open(url))
                elif event == "progress":
                    for key, data in value.items():
                        if key == "record_dir":
                            self.set_records(data)
                        elif key == "status":
                            if not self.stop.is_set():
                                self.status.set(data)
                        else:
                            suffix = {"cleared": " / 49", "step": " 步"}.get(key, "")
                            self.metrics[key].set(f"{data}{suffix}")
                else:
                    self.busy(False)
                    if event in ("error", "mismatch", "locked"):
                        self.status.set({"error": "运行异常", "mismatch": "倍率不符，已停止",
                                         "locked": "二级密码锁定，已停止"}[event])
                        self.badge.configure(fg="#FFACB8")
                        self.filter.set("全部")
                        self.render()
                        self.log(value, "异常" if event == "error" else "提醒")
                        if event == "locked":
                            messagebox.showwarning("请先解除二级密码锁定", value, parent=self.root)
                    elif self.stop.is_set():
                        self.status.set("已停止")
                        self.log("已停止操作。", "提醒")
                    else:
                        self.status.set(value)
        except queue.Empty:
            pass
        self.root.after(60, self.poll)

    def close(self):
        if self.running:
            self.request_stop()
            self.root.after(100, self.close)
            return
        self.root.destroy()


def main():
    root = tk.Tk()
    panel = ControlPanel(root)
    panel.check_for_updates()
    root.mainloop()


if __name__ == "__main__":
    main()
