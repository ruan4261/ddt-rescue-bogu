"""Simple Tkinter control panel for previewing and running the game solver."""

from __future__ import annotations

from argparse import Namespace
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import scrolledtext, ttk

from .desktop import DesktopWindow, WindowInfo, find_game_window, list_visible_windows
from .model import BOARD_SIZE, Board, GameState, TargetType
from .play import run
from .target_images import TARGET_IMAGE_DIR, load_target_images
from .vision import GameVision


class ControlPanel:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("解救啵咕 · 自动游玩控制台")
        self.root.geometry("1080x1050")
        self.root.minsize(980, 920)

        self.window_choice = tk.StringVar(value="")
        self.window_choices: list[WindowInfo] = []
        self.target_image_paths: dict[TargetType, Path] = {}
        self.target_image_error = ""
        self._load_target_image_paths()
        self.target_photos: list[tk.PhotoImage] = []
        self.target_labels = [self._target_label(target) for target in TargetType]
        self.status = tk.StringVar(value="就绪 · 默认只预览，不会点击")
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.stop_event: threading.Event | None = None
        self.worker: threading.Thread | None = None
        self.state: GameState | None = None
        self.cell_types: list[TargetType | None] = [None] * (BOARD_SIZE * BOARD_SIZE)
        self.rescued_mask = 0
        self.cell_confidences: tuple[float, ...] | None = None
        self.state_loaded = False
        self.round_count_var = tk.IntVar(value=1)
        self.planner_mode_var = tk.StringVar(value="快速全盘模拟（自适应采样）")

        self._build_widgets()
        self._refresh_windows(log_result=False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_events)

    def _build_widgets(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="解救啵咕自动游玩", font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="先预览识别结果；确认窗口、提示和坐标正确后，再开始自动点击。",
            wraplength=700,
        ).pack(anchor="w", pady=(4, 12))

        self._build_target_gallery(outer)

        settings = ttk.LabelFrame(outer, text="运行设置", padding=10)
        settings.pack(fill="x")
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text="游戏窗口 / PID / HWND").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self.window_combo = ttk.Combobox(settings, textvariable=self.window_choice, state="readonly")
        self.window_combo.grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Button(settings, text="刷新窗口", command=self._refresh_windows).grid(row=0, column=2, padx=(8, 0), pady=4)
        ttk.Label(settings, text="自动通关局数").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Spinbox(settings, from_=1, to=50, textvariable=self.round_count_var, width=8).grid(
            row=1, column=1, sticky="w", pady=4
        )
        ttk.Label(settings, text="解法").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Combobox(
            settings,
            textvariable=self.planner_mode_var,
            values=("快速全盘模拟（自适应采样）", "全局精确（可能耗时很久）"),
            state="readonly",
            width=32,
        ).grid(row=2, column=1, sticky="w", pady=4)

        state_frame = ttk.LabelFrame(outer, text="棋盘状态表（双击格子修改目标类型/解救状态）", padding=8)
        state_frame.pack(fill="x", pady=(10, 0))
        columns = tuple(f"c{col}" for col in range(BOARD_SIZE))
        self.state_table = ttk.Treeview(state_frame, columns=columns, show="tree headings", height=BOARD_SIZE, selectmode="browse")
        self.state_table.heading("#0", text="行")
        self.state_table.column("#0", width=58, minwidth=58, stretch=False, anchor="center")
        for col, column in enumerate(columns):
            self.state_table.heading(column, text=f"第{col + 1}列")
            self.state_table.column(column, width=118, minwidth=92, stretch=True, anchor="center")
        self.state_table.pack(fill="x", expand=True)
        self.state_table.bind("<Double-1>", self._edit_cell)
        self._render_state_table()

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=12)
        self.read_board_button = ttk.Button(controls, text="读取棋盘", command=self._read_board_from_window)
        self.read_board_button.pack(side="left")
        self.preview_button = ttk.Button(controls, text="预览下一步", command=self._start_preview)
        self.preview_button.pack(side="left", padx=(8, 0))
        self.play_button = ttk.Button(controls, text="自动游玩", command=self._start_play)
        self.play_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(controls, text="停止求解/游玩", command=self._request_stop, state="disabled")
        self.stop_button.pack(side="left")
        ttk.Label(controls, textvariable=self.status).pack(side="right", padx=4)

        notice = ttk.LabelFrame(outer, text="操作范围", padding=9)
        notice.pack(fill="x", pady=(0, 10))
        ttk.Label(
            notice,
            text="快速模式每步求解目标为 2 秒内，截图和动画等待另计。已有连线只差一格时，预览会说明哪些落点因其他同类格能推进更多有效连线而被排除。国王提示下可对比十字和单格。估值包含本步，不保证全局最优。全局精确模式不限时。截图和点击前会激活所选窗口，遇到失焦遮罩会停止。继续下一局时，仅在费用为 3000、‘点券’未勾选且‘绑定点券’已勾选时自动确认重置。不会更改复选项、购买救援次数或开启十倍。",
            wraplength=900,
        ).pack(anchor="w")

        log_frame = ttk.LabelFrame(outer, text="识别与操作日志", padding=8)
        log_frame.pack(fill="both", expand=True)
        self.log_view = scrolledtext.ScrolledText(log_frame, height=8, wrap="word", state="disabled")
        self.log_view.pack(fill="both", expand=True)

    def _make_args(self, play: bool) -> Namespace:
        selected = self._selected_window()
        if not self.state_loaded and (
            any(target is not None for target in self.cell_types) or self.rescued_mask
        ):
            raise ValueError("棋盘表有未完成的手动设置；请先读取棋盘或填写全部 49 格后再运行。")
        return Namespace(
            window_title=selected.title,
            window_pid=selected.pid,
            window_handle=selected.hwnd,
            play=play,
            state_override=self.state if self.state_loaded else None,
            target_labels={int(target): self._target_label(target) for target in TargetType},
            rounds=int(self.round_count_var.get()),
            exact_planner=self.planner_mode_var.get().startswith("全局精确"),
            poll_interval=0.25,
            verify_timeout=2.5,
            startup_timeout=5.0,
        )

    def _selected_window(self) -> WindowInfo:
        selected = next((window for window in self.window_choices if window.label == self.window_choice.get()), None)
        if selected is None:
            raise ValueError("没有选中游戏窗口。请先打开小游戏窗口，再点“刷新窗口”并选择对应标题/PID/HWND。")
        return selected

    def _load_target_image_paths(self) -> None:
        try:
            self.target_image_paths = load_target_images()
            self.target_image_error = ""
        except (OSError, ValueError) as exc:
            self.target_image_paths = {}
            self.target_image_error = str(exc)

    def _target_label(self, target: TargetType) -> str:
        path = self.target_image_paths.get(target)
        return path.stem if path is not None else f"图样 {chr(65 + int(target))}"

    def _build_target_gallery(self, parent: ttk.Frame) -> None:
        gallery = ttk.LabelFrame(parent, text=f"七种目标图样（可在根目录“{TARGET_IMAGE_DIR.name}”中重命名图片）", padding=8)
        gallery.pack(fill="x", pady=(0, 10))
        self.gallery_cards = ttk.Frame(gallery)
        self.gallery_cards.pack(fill="x")
        self._render_target_gallery()
        ttk.Button(gallery, text="重新读取图样文件名", command=self._refresh_target_images).pack(anchor="e", padx=4, pady=(6, 0))

    def _render_target_gallery(self) -> None:
        for child in self.gallery_cards.winfo_children():
            child.destroy()
        self.target_photos.clear()
        for index, target in enumerate(TargetType):
            card = ttk.Frame(self.gallery_cards, padding=4)
            card.grid(row=0, column=index, sticky="nsew", padx=2)
            self.gallery_cards.columnconfigure(index, weight=1, uniform="target")
            image_path = self.target_image_paths.get(target, Path(__file__).with_name("assets") / f"{target.asset_key}.png")
            photo = tk.PhotoImage(file=str(image_path)).zoom(2, 2)
            self.target_photos.append(photo)
            ttk.Label(card, image=photo).pack(pady=(3, 5))
            ttk.Label(card, text=self._target_label(target), wraplength=112, justify="center").pack(fill="x")

    def _refresh_target_images(self) -> None:
        self._load_target_image_paths()
        self._render_target_gallery()
        self.target_labels = [self._target_label(target) for target in TargetType]
        self._render_state_table()
        if self.target_image_error:
            self.status.set(self.target_image_error)
            self._append_log(f"图样目录读取失败：{self.target_image_error}")
        else:
            self.status.set("已按图样文件名更新类别名称。")
            self._append_log("已按图样文件名更新类别名称。")

    def _read_board_from_window(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.status.set("请等当前任务结束后再读取棋盘。")
            return
        try:
            selected = self._selected_window()
            info = find_game_window(selected.title, pid=selected.pid, hwnd=selected.hwnd)
            frame = DesktopWindow(info).capture()
            read = GameVision().read_board(frame)
            self.cell_confidences = read.target_confidences
            self._apply_state(GameState(read.board, read.rescued_mask))
            low = sum(score < 0.45 for score in read.target_confidences)
            self.status.set(f"已读取 7×7 棋盘；低置信度格 {low} 个，可双击表格手动修正。")
            self._append_log(f"棋盘已读取：已解救 {read.rescued_mask.bit_count()} 格，低置信度 {low} 格。")
        except Exception as exc:
            self.status.set(f"读取失败：{exc}")
            self._append_log(f"读取棋盘失败：{exc}")

    def _apply_state(self, state: object) -> None:
        if not isinstance(state, GameState):
            return
        self.state = state
        self.cell_types = list(state.board.cells)
        self.rescued_mask = state.rescued_mask
        self.state_loaded = True
        self._render_state_table()

    def _render_state_table(self) -> None:
        for item in self.state_table.get_children(""):
            self.state_table.delete(item)
        for row in range(BOARD_SIZE):
            values = []
            for col in range(BOARD_SIZE):
                index = row * BOARD_SIZE + col
                target = self.cell_types[index]
                if target is None:
                    status = "已救" if self.rescued_mask & (1 << index) else "待救"
                    values.append(f"未读取 · {status}")
                    continue
                rescued = bool(self.rescued_mask & (1 << index))
                status = "已救" if rescued else "待救"
                low_confidence = (
                    self.cell_confidences is not None
                    and index < len(self.cell_confidences)
                    and self.cell_confidences[index] < 0.45
                )
                mark = "? " if low_confidence else ""
                values.append(f"{mark}{self._target_label(target)} · {status}")
            self.state_table.insert("", "end", iid=f"r{row}", text=f"第{row + 1}行", values=tuple(values))

    def _edit_cell(self, event) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        if self.state_table.identify_region(event.x, event.y) != "cell":
            return
        row_id = self.state_table.identify_row(event.y)
        column_id = self.state_table.identify_column(event.x)
        if not row_id or not column_id or column_id == "#0":
            return
        row = int(row_id[1:])
        col = int(column_id[1:]) - 1
        index = row * BOARD_SIZE + col
        current_type = self.cell_types[index] or TargetType.BLUE_HELMET_RED_STRIPE
        is_rescued = bool(self.rescued_mask & (1 << index))

        dialog = tk.Toplevel(self.root)
        dialog.title(f"编辑第 {row + 1} 行、第 {col + 1} 列")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="目标外观类别").grid(row=0, column=0, sticky="w", pady=5)
        type_var = tk.StringVar(value=self._target_label(current_type))
        type_box = ttk.Combobox(body, textvariable=type_var, values=self.target_labels, state="readonly", width=24)
        type_box.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=5)
        ttk.Label(body, text="格子状态").grid(row=1, column=0, sticky="w", pady=5)
        rescued_var = tk.StringVar(value="已解救" if is_rescued else "待解救")
        ttk.Combobox(body, textvariable=rescued_var, values=("待解救", "已解救"), state="readonly", width=24).grid(
            row=1, column=1, sticky="ew", padx=(10, 0), pady=5
        )

        def save() -> None:
            target = next((candidate for candidate in TargetType if self._target_label(candidate) == type_var.get()), None)
            if target is None:
                return
            self.cell_types[index] = target
            mask = self.rescued_mask
            if rescued_var.get() == "已解救":
                mask |= 1 << index
            else:
                mask &= ~(1 << index)
            if self.cell_confidences is not None:
                confidence_copy = list(self.cell_confidences)
                confidence_copy[index] = 1.0
                self.cell_confidences = tuple(confidence_copy)
            self._rebuild_state(mask)
            self._append_log(f"已手动修改 ({row + 1},{col + 1})：{self._target_label(target)} · {rescued_var.get()}。")
            dialog.destroy()

        buttons = ttk.Frame(body)
        buttons.grid(row=2, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="right")
        ttk.Button(buttons, text="保存", command=save).pack(side="right", padx=(0, 8))
        dialog.grab_set()

    def _rebuild_state(self, rescued_mask: int | None = None) -> None:
        if rescued_mask is not None:
            self.rescued_mask = rescued_mask
        if any(target is None for target in self.cell_types):
            self.state_loaded = False
            self.state = None
        else:
            mask = self.rescued_mask
            moves = self.state.moves if self.state is not None else 0
            self.state = GameState(Board(tuple(self.cell_types)), mask, moves)
            self.state_loaded = True
        self._render_state_table()

    def _start_preview(self) -> None:
        self._launch(play=False)

    def _start_play(self) -> None:
        self._launch(play=True)

    def _refresh_windows(self, log_result: bool = True) -> None:
        try:
            windows = list_visible_windows()
        except Exception as exc:
            self.status.set(f"窗口枚举失败：{exc}")
            return
        self.window_choices = windows
        labels = [window.label for window in windows]
        self.window_combo.configure(values=labels)
        current = self.window_choice.get()
        if current in labels:
            selected_label = current
        else:
            preferred = next((window for window in windows if window.title == "萨摩耶超白"), None)
            selected_label = preferred.label if preferred else ""
        self.window_choice.set(selected_label)
        if not windows:
            message = "未发现尺寸合适的可见窗口；请打开小游戏窗口后点“刷新窗口”。"
            self.status.set(message)
            if log_result:
                self._append_log(message)
        else:
            selected = next((window for window in windows if window.label == selected_label), None)
            summary = f"发现 {len(windows)} 个游戏尺寸窗口。"
            if selected:
                summary += f" 当前选择：{selected.label}，尺寸 {selected.width}x{selected.height}。"
            self.status.set(summary)
            if log_result:
                self._append_log(summary)

    def _launch(self, play: bool) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            args = self._make_args(play)
            if not 1 <= args.rounds <= 50:
                raise ValueError("自动通关局数需要在 1 到 50 之间")
        except (ValueError, RuntimeError, tk.TclError) as exc:
            self.status.set(f"设置错误：{exc}")
            return

        self.stop_event = threading.Event()
        solving = "全局精确求解" if args.exact_planner else "快速策略计算"
        self.status.set(f"正在{solving}…")
        self.preview_button.configure(state="disabled")
        self.play_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        action = "预览下一步（不会点击）" if not play else f"自动游玩，目标 {args.rounds} 局"
        self._append_log(f"开始{action}；策略={self.planner_mode_var.get()}。")
        self.worker = threading.Thread(target=self._worker_main, args=(args, self.stop_event), daemon=True)
        self.worker.start()

    def _worker_main(self, args: Namespace, stop_event: threading.Event) -> None:
        try:
            run(
                args,
                log=lambda message: self.events.put(("log", message)),
                stop_event=stop_event,
                on_state=lambda state: self.events.put(("state", state)),
            )
            self.events.put(("done", "预览完成" if not args.play else "自动任务结束"))
        except Exception as exc:  # keep UI responsive and report the failure
            self.events.put(("error", str(exc)))

    def _request_stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
            self.status.set("正在停止求解；不会执行下一次点击…")
            self.stop_button.configure(state="disabled")

    def _poll_events(self) -> None:
        try:
            while True:
                kind, message = self.events.get_nowait()
                if kind == "log":
                    self._append_log(str(message))
                elif kind == "state":
                    self._apply_state(message)
                elif kind == "done":
                    self.status.set(str(message))
                    self._set_idle()
                elif kind == "error":
                    self._append_log(f"已停止：{message}")
                    status = "已取消求解/游玩" if "求解已取消" in str(message) else "已停止 · 请检查窗口/模板或识别置信度"
                    self.status.set(status)
                    self._set_idle()
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _set_idle(self) -> None:
        self.preview_button.configure(state="normal")
        self.play_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def _append_log(self, message: str) -> None:
        self.log_view.configure(state="normal")
        self.log_view.insert("end", message.rstrip() + "\n\n")
        self.log_view.see("end")
        self.log_view.configure(state="disabled")

    def _on_close(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    ControlPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
