"""Live game bridge: recognize, plan, click, verify and optionally reset rounds."""

from __future__ import annotations

import argparse
import sys
import threading
import time

from .exact_planner import ExactExpectedPlanner
from .line_planner import HybridPlanner
from .model import (
    BOARD_SIZE, CELL_COUNT, WINNING_LINE_MASKS, GameState, Move, TargetType,
    apply_move, has_won, legal_moves, move_effect,
)
from .planner import PlanningResult, SearchCancelled
from .screen_controls import ScreenControls
from .vision import GameVision, VisionError


FULL_MASK = (1 << CELL_COUNT) - 1


def _describe_target(target: TargetType, labels: dict[int, str] | None = None) -> str:
    return labels.get(int(target), target.label) if labels else target.label


def _print_log(message: str) -> None:
    print(message)
    print()


def _new_planner(board, args, stop_event, log):
    if getattr(args, "exact_planner", False):
        return ExactExpectedPlanner(
            board,
            stop_event=stop_event,
            on_progress=lambda count: log(f"全局精确求解：已计算 {count:,} 个局面。"),
        )
    return HybridPlanner(board, stop_event=stop_event)


def _plan_summary(state: GameState, clue: TargetType, plan: PlanningResult) -> str:
    cleared = move_effect(state.board, plan.move.index, clue) & ~state.rescued_mask
    effect = f"预计新救 {cleared.bit_count()} 格"
    if has_won(state.rescued_mask | cleared):
        return f"{effect}，本步即可通关。"
    if plan.time_limited and not plan.simulations:
        return f"{effect}。首批模拟未在时限内完成，本步采用两步连线估值。"
    if not plan.simulations:
        return f"{effect}，含本步的期望解救次数为 {plan.expected_moves:.3f}。"
    timing = "已到时间预算，按完整批次计算。" if plan.time_limited else ""
    return (
        f"{effect}。已模拟比较 {len(plan.candidate_estimates)} 个落点，"
        f"该格模拟 {plan.simulations} 次，含本步平均还需 {plan.expected_moves:.3f} 次解救。{timing}"
    )


def _route_comparison(state: GameState, plan: PlanningResult, describe_target) -> str:
    def name(i: int) -> str:
        if i < BOARD_SIZE:
            return f"第 {i + 1} 行"
        if i < 2 * BOARD_SIZE:
            return f"第 {i - BOARD_SIZE + 1} 列"
        return "主对角线" if i == 2 * BOARD_SIZE else "副对角线"

    missing = [line & ~state.rescued_mask for line in WINNING_LINE_MASKS]
    gaps = []
    waiting = set()
    for i, mask in enumerate(missing):
        if mask.bit_count() == 1:
            index = mask.bit_length() - 1
            target = state.board.cells[index]
            waiting.add(target)
            r, c = divmod(index, BOARD_SIZE)
            gaps.append(f"{name(i)}只差 ({r + 1},{c + 1}) 的{describe_target(target)}")
    blocked = sum(1 << i for i, target in enumerate(state.board.cells) if target in waiting)
    details = ["，".join(gaps) + "。仍需这些类别的其他连线无法更早通关。"]
    for m in (plan.move, *plan.dominated):
        routes = [name(i) for i, mask in enumerate(missing) if mask & (1 << m.index) and not mask & blocked]
        action = "推荐" if m == plan.move else "排除"
        progress = "可推进" + "、".join(routes) if routes else "无法推进其他有效连线"
        details.append(f"{action} ({m.row + 1},{m.col + 1})，{progress}。")
    return "\n".join(details)


def _king_comparison(state: GameState, plan: PlanningResult) -> str:
    """Compare all King centers and the leading single on the same sample."""
    counts = dict(plan.candidate_samples)
    rows = []
    shown_single = False
    for move, mean in plan.candidate_estimates:
        if counts.get(move) != plan.simulations:
            continue
        is_king = state.board.cells[move.index] == TargetType.YELLOW_JELLY_KING
        if not is_king and shown_single:
            continue
        shown_single |= not is_king
        effect = move_effect(state.board, move.index, TargetType.YELLOW_JELLY_KING)
        size = (effect & ~state.rescued_mask).bit_count()
        kind = "十字" if is_king else "单格"
        rows.append(f"({move.row + 1},{move.col + 1}) {kind}新救 {size} 格，平均 {mean:.3f} 次")
    return "国王提示候选对比（含本步，越少越好）\n" + "\n".join(rows) if len(rows) > 1 else ""


def _validate_planned_move(
    state: GameState,
    clue: TargetType,
    move: Move,
    describe_target,
) -> TargetType:
    """Refuse a planner result that disagrees with the live prompt and board."""

    if move not in legal_moves(state, clue):
        raise VisionError(
            f"安全校验失败：提示={describe_target(clue)}，建议格 "
            f"({move.row + 1},{move.col + 1}) 不属于可解救目标；没有点击。"
        )
    selected_type = state.board.cells[move.index]
    if clue != TargetType.YELLOW_JELLY_KING and selected_type not in (
        clue,
        TargetType.YELLOW_JELLY_KING,
    ):
        raise VisionError(
            f"安全校验失败：提示={describe_target(clue)}，但建议格 "
            f"({move.row + 1},{move.col + 1}) 识别为 "
            f"{describe_target(selected_type)}；没有点击。"
        )
    return selected_type


def _read_initial_frame(window, vision, args, state_override=None):
    deadline = time.monotonic() + args.startup_timeout
    last_error: Exception | None = None
    previous_clue = None
    stable_hint_frames = 0
    while True:
        frame = window.capture()
        try:
            board_read = None if state_override is not None else vision.read_board(frame)
            hint_read = vision.read_hint(frame)
            if not hint_read.confident:
                raise VisionError(
                    "右上角解救目标识别置信度不足 "
                    f"(top={hint_read.confidence:.3f}, gap={hint_read.margin:.3f})"
                )
            if hint_read.clue == previous_clue:
                stable_hint_frames += 1
            else:
                previous_clue = hint_read.clue
                stable_hint_frames = 1
            if stable_hint_frames < 2:
                if time.monotonic() >= deadline:
                    raise VisionError("右上角解救目标未稳定")
                time.sleep(args.poll_interval)
                continue
            state = state_override if state_override is not None else GameState(board_read.board, board_read.rescued_mask)
            return frame, state, hint_read, board_read
        except VisionError as exc:
            last_error = exc
            previous_clue = None
            stable_hint_frames = 0
            if time.monotonic() >= deadline:
                raise VisionError(f"无法稳定识别当前界面：{last_error}") from exc
            time.sleep(0.25)


def _read_action_hint(
    window,
    vision,
    timeout: float,
    poll_interval: float,
    settle_for: float | None = None,
):
    """Read the live prompt immediately before planning an action.

    The prompt can refresh after the clicked cell loses its ice, so a hint
    captured during click verification must never be carried into the next
    planning step. Require consecutive confident readings and allow the game
    animation a short settling period before accepting the current prompt.
    """

    started = time.monotonic()
    deadline = started + timeout
    if settle_for is None:
        settle_for = max(0.5, poll_interval * 2)
    previous_clue = None
    stable_frames = 0
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        frame = window.capture()
        try:
            hint = vision.read_hint(frame)
            if not hint.confident:
                raise VisionError(
                    "右上角解救目标识别置信度不足 "
                    f"(top={hint.confidence:.3f}, gap={hint.margin:.3f})"
                )
            if hint.clue == previous_clue:
                stable_frames += 1
            else:
                previous_clue = hint.clue
                stable_frames = 1
            if stable_frames >= 2 and time.monotonic() - started >= settle_for:
                return frame, hint
        except VisionError as exc:
            last_error = exc
            previous_clue = None
            stable_frames = 0
        time.sleep(poll_interval)
    detail = f"：{last_error}" if last_error is not None else ""
    raise VisionError(f"动作前未能稳定识别右上角解救目标{detail}；没有点击棋盘。")


def _wait_for_full_rescue(window, vision, timeout: float, poll_interval: float):
    deadline = time.monotonic() + timeout
    stable = 0
    latest = None
    while time.monotonic() < deadline:
        frame = window.capture()
        read = vision.read_board(frame)
        if read.rescued_mask == FULL_MASK:
            stable += 1
            latest = (frame, read)
            if stable >= 2:
                return latest
        else:
            stable = 0
        time.sleep(poll_interval)
    raise VisionError("已形成胜利连线，但没有在时限内确认49格都已去冰；为避免误重置，已停止。")


def _reset_and_load_round(window, vision, controls, args, log):
    reset_x, reset_y = vision.scaled_point(vision.config.reset_button_point)
    window.click(reset_x, reset_y)
    log("已确认棋盘49格全部去冰；点击“重置区域”，等待费用确认框。")

    deadline = time.monotonic() + max(8.0, args.startup_timeout)
    dialog = None
    while time.monotonic() < deadline:
        frame = window.capture()
        try:
            dialog = controls.read_reset_dialog(frame)
            break
        except VisionError:
            time.sleep(args.poll_interval)
    if dialog is None:
        raise VisionError("点击重置区域后未确认3000点券弹窗；没有点击弹窗中的按钮。")

    controls.validate_reset_dialog(dialog)
    log(
        "已核对重置弹窗：3000点券；“点券”未勾选、 “绑定点券”已勾选，复选框保持原样。"
    )
    confirm_x, confirm_y = vision.scaled_point(vision.config.reset_confirm_point)
    window.click(confirm_x, confirm_y)
    log("已按默认绑定点券选项确认重置。")

    deadline = time.monotonic() + max(10.0, args.startup_timeout * 2)
    stable = 0
    latest = None
    while time.monotonic() < deadline:
        frame = window.capture()
        try:
            read = vision.read_board(frame)
        except VisionError:
            stable = 0
            time.sleep(args.poll_interval)
            continue
        if read.rescued_mask != 0:
            stable = 0
            time.sleep(args.poll_interval)
            continue
        try:
            count = controls.read_remaining_count(frame)
        except VisionError:
            stable = 0
            time.sleep(args.poll_interval)
            continue
        if count == 0:
            raise VisionError("新一轮剩余解救次数显示为0；按设置停止，没有点击棋盘。")
        try:
            hint = vision.read_hint(frame)
        except VisionError:
            stable = 0
            time.sleep(args.poll_interval)
            continue
        stable += 1
        latest = (frame, GameState(read.board), hint)
        if stable >= 2:
            return latest
        time.sleep(args.poll_interval)
    raise VisionError("已确认重置，但未稳定识别到新一轮的全冰封棋盘和可用次数。")


def run(
    args: argparse.Namespace,
    log=_print_log,
    stop_event: threading.Event | None = None,
    on_state=None,
) -> int:
    from .desktop import DesktopWindow, find_game_window

    info = find_game_window(
        getattr(args, "window_title", None),
        pid=getattr(args, "window_pid", None),
        hwnd=getattr(args, "window_handle", None),
    )
    window = DesktopWindow(info)
    vision = GameVision()
    target_labels = getattr(args, "target_labels", None)
    describe_target = lambda target: _describe_target(target, target_labels)
    state_override = getattr(args, "state_override", None)
    frame, state, hint_read, board_read = _read_initial_frame(window, vision, args, state_override)
    if on_state is not None:
        on_state(state)

    if not args.play:
        started = time.perf_counter()
        planner = _new_planner(state.board, args, stop_event, log)
        if has_won(state):
            log("当前棋盘已经满足胜利连线，无需预览下一步。")
            return 0
        plan = planner.choose_move(state, hint_read.clue)
        elapsed = time.perf_counter() - started
        selected_type = _validate_planned_move(state, hint_read.clue, plan.move, describe_target)
        x, y = vision.click_point(plan.move)
        log(
            f"窗口={info.title!r} PID={info.pid} HWND=0x{info.hwnd:X} {info.width}x{info.height}。"
            f"提示={describe_target(hint_read.clue)}（图像分 {hint_read.confidence:.3f}，分差 {hint_read.margin:.3f}），"
            f"目标={describe_target(selected_type)}。"
            f"建议点击第 {plan.move.row + 1} 行、第 {plan.move.col + 1} 列（窗口坐标 {x},{y}），"
            f"{_plan_summary(state, hint_read.clue, plan)}求解耗时 {elapsed:.2f} 秒。"
        )
        if plan.dominated:
            log(_route_comparison(state, plan, describe_target))
        if hint_read.clue == TargetType.YELLOW_JELLY_KING and plan.simulations:
            comparison = _king_comparison(state, plan)
            if comparison:
                log(comparison)
        log("当前为预览模式，没有发送点击。")
        return 0

    controls = ScreenControls()
    remaining = controls.read_remaining_count(frame)
    if remaining == 0:
        log("剩余解救次数识别为0；按设置立即停止，没有点击棋盘。")
        return 0
    log(f"已确认剩余解救次数大于0；自动目标为通关 {args.rounds} 局。")

    rounds = max(1, int(args.rounds))
    start_round = 1
    if has_won(state):
        frame, board_read = _wait_for_full_rescue(window, vision, 8.0, args.poll_interval)
        state = GameState(board_read.board, board_read.rescued_mask, state.moves)
        if on_state is not None:
            on_state(state)
        log("启动时棋盘已处于通关后的全解救状态；将其计为第1局。")
        if rounds == 1:
            return 0
        frame, state, hint_read = _reset_and_load_round(window, vision, controls, args, log)
        start_round = 2
        if on_state is not None:
            on_state(state)

    for round_number in range(start_round, rounds + 1):
        if stop_event is not None and stop_event.is_set():
            log("收到停止请求；不会执行下一次点击。")
            return 0
        planner = _new_planner(state.board, args, stop_event, log)
        moved = False
        while not has_won(state):
            if stop_event is not None and stop_event.is_set():
                log("收到停止请求；不会执行下一次点击。")
                return 0

            # Always take the clue from a fresh, settled frame for this move.
            # Do not reuse the prompt captured during the previous click check.
            frame, hint_read = _read_action_hint(
                window, vision, args.startup_timeout, args.poll_interval
            )
            remaining = controls.read_remaining_count(frame)
            if remaining == 0:
                log("剩余解救次数识别为0；按设置停止。")
                return 0
            clue = hint_read.clue
            log(
                f"动作前实时提示={describe_target(clue)}，图像分 {hint_read.confidence:.3f}，"
                f"分差 {hint_read.margin:.3f}。"
            )
            started = time.perf_counter()
            plan = planner.choose_move(state, clue)
            elapsed = time.perf_counter() - started
            if stop_event is not None and stop_event.is_set():
                return 0
            log(f"求解耗时 {elapsed:.2f} 秒。{_plan_summary(state, clue, plan)}")
            # Exact planning may take a while. Recheck the prompt after solving
            # so even a late refresh cannot make us click for the old clue.
            confirm_frame, confirm_hint = _read_action_hint(
                window,
                vision,
                args.startup_timeout,
                args.poll_interval,
                settle_for=0.0,
            )
            if confirm_hint.clue != clue:
                log(
                    f"求解期间提示从 {describe_target(clue)} 刷新为 "
                    f"{describe_target(confirm_hint.clue)}；丢弃旧建议并重新计算。"
                )
                frame, hint_read = confirm_frame, confirm_hint
                continue
            frame = confirm_frame
            if controls.read_remaining_count(frame) == 0:
                log("剩余解救次数识别为0；按设置停止，没有点击。")
                return 0
            selected_type = _validate_planned_move(state, clue, plan.move, describe_target)
            next_state = apply_move(state, clue, plan.move)
            expected_cells = tuple(
                index
                for index in range(CELL_COUNT)
                if next_state.rescued_mask & (1 << index)
                and not state.rescued_mask & (1 << index)
            )
            x, y = vision.click_point(plan.move)
            if stop_event is not None and stop_event.is_set():
                return 0
            window.click(x, y)

            after = frame
            changed: tuple[int, ...] = ()
            deadline = time.monotonic() + args.verify_timeout
            while time.monotonic() < deadline:
                time.sleep(args.poll_interval)
                after = window.capture()
                changed = vision.changed_cells(frame, after, state, clue, plan.move)
                if set(expected_cells).issubset(changed):
                    break
            missing_cells = tuple(index for index in expected_cells if index not in changed)
            if missing_cells:
                if plan.move.index not in changed:
                    reason = "未确认所选格去冰"
                elif len(expected_cells) > 1:
                    reason = "国王自救十字效果未全部确认"
                else:
                    reason = "未确认预期解救效果"
                raise VisionError(
                    f"点击第 {plan.move.row + 1} 行、第 {plan.move.col + 1} 列后{reason} "
                    f"（确认 {len(expected_cells) - len(missing_cells)}/{len(expected_cells)} 格）；"
                    "为避免状态失步或重复点击，已停止。"
                )

            state = next_state
            moved = True
            if on_state is not None:
                on_state(state)
            log(
                f"第 {round_number}/{rounds} 局：成功解救 ({plan.move.row + 1},{plan.move.col + 1})，"
                f"目标={describe_target(selected_type)}，本次同时去冰 {len(changed)} 格，"
                f"提示={describe_target(clue)}。"
            )
            frame = after
            if has_won(state):
                log(f"第 {round_number} 局已形成7连线；等待游戏将49格全部显示为已解救。")
                frame, board_read = _wait_for_full_rescue(window, vision, 8.0, args.poll_interval)
                state = GameState(board_read.board, board_read.rescued_mask, state.moves)
                if on_state is not None:
                    on_state(state)
                log(f"第 {round_number}/{rounds} 局通关确认：49格全部去冰。")
                if round_number >= rounds:
                    log("已达到设定通关局数，停止自动操作。")
                    return 0
                frame, state, hint_read = _reset_and_load_round(window, vision, controls, args, log)
                if on_state is not None:
                    on_state(state)
                moved = True
                break

        if has_won(state) and round_number >= rounds:
            return 0
        if not moved:
            raise VisionError("本局没有执行动作，也未检测到胜利状态。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="自动识别并游玩弹弹堂3的解救啵咕小游戏")
    parser.add_argument("--window-title", default=None, help="目标窗口标题；操作台中可按PID/HWND选择")
    parser.add_argument("--pid", type=int, default=None, help="目标Windows进程PID")
    parser.add_argument("--hwnd", type=lambda value: int(value, 0), default=None, help="目标窗口句柄")
    parser.add_argument("--rounds", type=int, default=1, help="自动通关局数")
    parser.add_argument("--planner", choices=("fast", "exact"), default="fast", help="快速近似或全局精确策略")
    parser.add_argument("--play", action="store_true", help="发送真实点击；默认仅预览")
    parser.add_argument("--poll-interval", type=float, default=0.25, help="点击后检查间隔秒数")
    parser.add_argument("--verify-timeout", type=float, default=3.0, help="等待目标去冰的最长时间")
    parser.add_argument("--startup-timeout", type=float, default=5.0, help="等待棋盘/提示动画消失的时间")
    args = parser.parse_args()
    args.window_pid = args.pid
    args.window_handle = args.hwnd
    args.exact_planner = args.planner == "exact"
    args.rounds = max(1, args.rounds)
    if args.poll_interval <= 0 or args.verify_timeout <= 0 or args.startup_timeout <= 0:
        parser.error("poll-interval、verify-timeout 和 startup-timeout 必须为正数")
    try:
        return run(args)
    except (RuntimeError, VisionError, ValueError, SearchCancelled) as exc:
        print(f"已停止：{exc}\n", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
