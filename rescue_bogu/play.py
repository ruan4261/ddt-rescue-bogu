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
from .planner import (ALGORITHMS, DEFAULT_ALGORITHM, DEFAULT_STRATEGY, EARLY_DISCOUNT,
                      PlannerConfig, PlanningResult, SearchCancelled, STRATEGIES)
from .records import Recorder, cells, lines, now, snapshot
from .screen_controls import ScreenControls
from .vision import GameVision, InputConflict, VisionError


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
    return HybridPlanner(board, stop_event=stop_event, strategy=getattr(args, "strategy", DEFAULT_STRATEGY),
                         algorithm=getattr(args, "algorithm", DEFAULT_ALGORITHM),
                         discount=getattr(args, "discount", EARLY_DISCOUNT),
                         adaptive=getattr(args, "adaptive", True))


def _plan_summary(state: GameState, clue: TargetType, plan: PlanningResult) -> str:
    cleared = move_effect(state.board, plan.move.index, clue) & ~state.rescued_mask
    effect = f"预计新救 {cleared.bit_count()} 格"
    if has_won(state.rescued_mask | cleared):
        return f"{effect}，本步即可通关。"
    if plan.time_limited and not plan.simulations:
        return f"{effect}。首批模拟未在时限内完成，本步采用连线估值。"
    if not plan.simulations:
        return f"{effect}，含本步的期望解救次数为 {plan.expected_moves:.3f}。"
    timing = "已到时间预算，按完整批次计算。" if plan.time_limited else ""
    if plan.deepened or plan.depth_limited:
        timing += f"候选接近，{plan.depth_summary}。"
    if plan.short_wins:
        timing += f"选中后两步内最优通关率 {dict(plan.short_wins)[plan.move]:.2%}。"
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
    early = dict(plan.early_scores)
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
        rows.append(f"({move.row + 1},{move.col + 1}) {kind}新救 {size} 格，平均 {mean:.3f} 次，早胜分 {early[move]:.4f}")
    return "国王提示候选对比（平均次数越低越好，早胜分越高越好）\n" + "\n".join(rows) if len(rows) > 1 else ""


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


def _snapshot_key(state, hint):
    # The appearance of a cleared tile changes. Its class no longer matters.
    frozen = tuple(t for i, t in enumerate(state.board.cells) if not state.is_rescued(i))
    return state.rescued_mask, frozen, hint.clue


def _check_stop(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise SearchCancelled("已停止操作。")


def _capture(window, controls):
    frame = window.capture()
    if controls is not None:
        controls.check_lock(frame)
    return frame


def _read_live(window, vision, args, stop_event, settle=0.0, confirmed=0, *,
               controls=None, factor=None):
    """Read the complete position and clue together on two stable frames."""
    started = time.monotonic()
    previous = None
    detail = "棋盘或提示仍在变化"
    while time.monotonic() - started < args.startup_timeout:
        _check_stop(stop_event)
        try:
            frame = _capture(window, controls)
            read = vision.read_board(frame)
            state = GameState(read.board, read.rescued_mask)
            missing = confirmed & ~state.rescued_mask
            if missing:
                i = (missing & -missing).bit_length() - 1
                raise VisionError(f"已去冰格 ({i//7+1}, {i%7+1}) 持续显示冰块，请检查是否已换局。")
            hint = None if state.rescued_mask == FULL_MASK else vision.read_hint(frame)
            if hint is not None and not hint.confident:
                raise VisionError(
                    f"解救目标不明确（图像分 {hint.confidence:.3f}，分差 {hint.margin:.3f}）"
                )
            key = FULL_MASK if hint is None else _snapshot_key(state, hint)
            if controls is not None:
                if hint is None:
                    key = key, controls.has_free_reset(frame)
                else:
                    multiplier = controls.read_multiplier(frame)
                    if multiplier is None:
                        raise VisionError("无法确认当前解救倍数，等待画面恢复。")
                    if factor is not None:
                        if multiplier != factor:
                            raise VisionError(f"当前倍率与本局 ×{factor} 不符，未点击。")
                        key = key, multiplier, controls.read_remaining_count(frame)
                    else:
                        key = key, multiplier, controls.matches(frame, "claim"), controls.matches(frame, "ten_blue")
            key = key, vision.offset
            if key == previous and time.monotonic() - started >= settle:
                _check_stop(stop_event)
                return frame, state, hint
            previous = key
            detail = "棋盘或提示仍在变化"
        except VisionError as exc:
            previous = None
            detail = str(exc)
        time.sleep(args.poll_interval)
    raise VisionError(f"无法稳定读取游戏画面。{detail}")


def _wait_for_full_rescue(window, vision, timeout: float, poll_interval: float, stop_event):
    deadline = time.monotonic() + timeout
    stable = 0
    previous = None
    while time.monotonic() < deadline:
        _check_stop(stop_event)
        try:
            frame = window.capture()
            read = vision.read_board(frame)
        except VisionError:
            stable = 0
            time.sleep(poll_interval)
            continue
        if read.rescued_mask == FULL_MASK:
            stable = stable + 1 if previous == vision.offset else 1
            previous = vision.offset
            if stable >= 2:
                return frame, read
        else:
            stable = 0
        time.sleep(poll_interval)
    raise VisionError("已形成胜利连线，但没有在时限内确认49格都已去冰；为避免误重置，已停止。")


def _reset_and_load_round(window, vision, controls, args, log, stop_event, completed_frame):
    vision.check_frame(completed_frame)
    free = controls.has_free_reset(completed_frame)
    _check_stop(stop_event)
    reset_x, reset_y = vision.scaled_point(vision.config.reset_button_point)
    window.click(reset_x, reset_y)
    log("已识别免费标识，点击重置区域，等待新棋盘。" if free else
        "已点击重置区域，等待费用确认框或新棋盘。")

    timeout = max(10.0, args.startup_timeout * 2)
    deadline = time.monotonic() + timeout
    paid_confirmed = False
    dialog_frames = 0
    dialog_offset = None
    detail = ""
    stable = 0
    latest = None
    while time.monotonic() < deadline:
        _check_stop(stop_event)
        try:
            frame = _capture(window, controls)
            vision.check_frame(frame)
        except VisionError as exc:
            detail = str(exc)
            stable = dialog_frames = 0
            time.sleep(args.poll_interval)
            continue
        if not paid_confirmed:
            try:
                dialog = controls.read_reset_dialog(frame)
            except VisionError:
                dialog_frames = 0  # A direct reset may already have loaded the next board.
            else:
                stable = 0
                if free:
                    raise VisionError("识别到免费标识后出现付费弹窗，已停止，未确认扣费。")
                try:
                    controls.validate_reset_dialog(dialog)
                    dialog_frames = dialog_frames + 1 if dialog_offset == vision.offset else 1
                    dialog_offset = vision.offset
                    if dialog_frames >= 2:
                        _check_stop(stop_event)
                        window.click(*vision.scaled_point(vision.config.reset_confirm_point))
                        paid_confirmed = True
                        log("已连续核对并确认重置费用 3000 绑定点券，未更改复选框。")
                        deadline = time.monotonic() + timeout
                except VisionError as exc:
                    detail = str(exc)
                    dialog_frames = 0
                time.sleep(args.poll_interval)
                continue
        try:
            read = vision.read_board(frame)
            if read.rescued_mask:
                raise VisionError("正在等待新棋盘。")
            count = controls.read_remaining_count(frame)
            hint = vision.read_hint(frame)
            multiplier = controls.read_multiplier(frame)
            if not hint.confident or multiplier is None:
                raise VisionError("新棋盘的提示或倍率不明确。")
            key = vision.offset, read.board, hint.clue, count, multiplier, controls.matches(frame, "ten_blue")
        except VisionError as exc:
            detail = str(exc)
            stable = 0
            time.sleep(args.poll_interval)
            continue
        stable = stable + 1 if latest == key else 1
        latest = key
        if stable >= 2:
            if count == 0:
                raise VisionError("新一轮剩余解救次数显示为0；按设置停止，没有点击棋盘。")
            log("重置成功，已确认新棋盘。" if paid_confirmed else "免费重置成功，已确认新棋盘。")
            return frame, GameState(read.board), hint
        time.sleep(args.poll_interval)
    raise VisionError(f"重置后未稳定识别到新一轮的全冰封棋盘、提示和可用次数，未重复点击。{detail}")


def _button_click(window, vision, frame, point, stop_event):
    vision.check_frame(frame)
    _check_stop(stop_event)
    window.click(*vision.locator.point(frame, point))


def _enable_ten(window, vision, controls, args, frame, log, stop_event):
    if not (controls.read_multiplier(frame) == 1 and controls.matches(frame, "ten_blue")):
        raise VisionError("未确认当前为一倍且十倍按钮可用，已停止，请检查游戏倍率。")
    _button_click(window, vision, frame, (718, 441), stop_event)
    previous = None
    deadline = time.monotonic() + args.startup_timeout
    stable = 0
    while time.monotonic() < deadline:
        _check_stop(stop_event)
        try:
            dialog = _capture(window, controls)
            vision.check_frame(dialog)
            if controls.ten_dialog(dialog):
                stable = stable + 1 if previous == vision.offset else 1
                previous = vision.offset
            else:
                stable = 0
            if stable >= 2:
                _button_click(window, vision, dialog, (340, 431), stop_event)
                log("已连续核实十倍解救费用 27000 绑定点券并确认。")
                break
        except VisionError:
            stable = 0
        time.sleep(args.poll_interval)
    else:
        raise VisionError("未核实 27000 绑定点券十倍解救弹窗，未点击确定。")
    deadline = time.monotonic() + args.startup_timeout
    stable = 0
    while time.monotonic() < deadline:
        _check_stop(stop_event)
        try:
            after = _capture(window, controls)
            vision.check_frame(after)
            insufficient = controls.matches(after, "insufficient", 0.78)
            if controls.read_multiplier(after) == 10:
                stable = stable + 1 if previous == vision.offset else 1
                previous = vision.offset
            else:
                stable = 0
        except VisionError:
            stable = 0
            time.sleep(args.poll_interval)
            continue
        if insufficient:
            raise VisionError("绑定点券不足，开启十倍需要 27000 绑定点券，已停止。")
        if stable >= 2:
            log("已确认十倍解救开启，每步消耗 10 次。")
            return
        time.sleep(min(0.12, args.poll_interval))
    raise VisionError("未能读到当前解救倍数 ×10，请核对游戏画面。已停止，不会重复确认。")


class MultiplierMismatch(VisionError):
    """The ongoing round does not match the requested mode."""


def _check_midgame_multiplier(multiplier, ten):
    if multiplier not in (1, 10):
        raise VisionError("无法确认当前解救倍数，已停止。请检查游戏画面。")
    if ten and multiplier == 1:
        raise MultiplierMismatch("本局已进行，当前为 1 倍。请将“十倍解救”切换为“关闭”，完成本局后再开启。")
    if not ten and multiplier == 10:
        raise MultiplierMismatch("本局已开启 10 倍解救，每步消耗 10 次。请将“十倍解救”切换为“开启 ×10”再接管，或手动完成本局。")


def _prepare_round(window, vision, controls, args, log, stop_event, update, number, ten, record=None):
    vision.round_board = None
    claimed = False
    started = False
    for _ in range(4):
        frame, initial, initial_hint = _read_live(
            window, vision, args, stop_event, settle=1.0 if claimed else 0, controls=controls
        )
        try:
            if initial.rescued_mask == FULL_MASK:
                if started:
                    raise VisionError("准备期间棋盘已通关，请重新接管。")
                update(status="重置区域")
                if number == 1:
                    log("接手时已全部通关，旧局不计入目标，先重置区域。")
                frame, initial, initial_hint = _reset_and_load_round(
                    window, vision, controls, args, log, stop_event, frame
                )
            vision.round_board = initial.board
            multiplier = controls.read_multiplier(frame)
            if initial.rescued_mask:
                _check_midgame_multiplier(multiplier, ten)
            if not started:
                if record:
                    record.start(initial, vision, frame, initial_hint, getattr(args, "target_labels", None),
                                 number, args.rounds, multiplier, ten)
                started = True
            if number == 1 and not claimed and controls.matches(frame, "claim"):
                _button_click(window, vision, frame, (869, 384), stop_event)
                claimed = True
                log("已尝试领取每日活跃奖励 5 次。")
                continue
            if multiplier == 10:
                log("当前解救倍数 ×10，继续本局，跳过开启。")
                return 10
            if ten:
                update(status="开启十倍")
                if not controls.matches(frame, "ten_blue"):
                    log("暂未确认十倍按钮可用，正在重新读取。")
                    continue
                _enable_ten(window, vision, controls, args, frame, log, stop_event)
                return 10
            return 1
        except InputConflict as exc:
            log(f"{exc} 正在重新检查游戏状态。")
    raise VisionError("多次未能确认操作条件，已停止。")


def _verify_click(window, vision, before, state, clue, move, args, stop_event):
    expected = move_effect(state.board, move.index, clue) & ~state.rescued_mask
    previous = None
    deadline = time.monotonic() + args.verify_timeout
    stable = 0
    while time.monotonic() < deadline:
        time.sleep(args.poll_interval)
        _check_stop(stop_event)
        try:
            changed = vision.changed_cells(before, window.capture(), state, clue, move)
        except VisionError:
            stable = 0
            continue
        if sum(1 << i for i in changed) == expected:
            stable = stable + 1 if previous == vision.offset else 1
            previous = vision.offset
        else:
            stable = 0
        if stable >= 2:
            return changed
    raise VisionError(f"({move.row+1}, {move.col+1}) 未连续确认去冰，已停止，避免重复点击。")


def run(
    args: argparse.Namespace,
    log=_print_log,
    stop_event: threading.Event | None = None,
    on_state=None,
    on_progress=None,
) -> int:
    with Recorder(log, on_progress, getattr(args, "replay_settings", None)) as record:
        return _run(args, record.event, stop_event, on_state, on_progress, record)


def _run(args, log, stop_event, on_state, on_progress, record):
    from .desktop import DesktopWindow, find_game_window

    info = find_game_window(
        getattr(args, "window_title", None),
        pid=getattr(args, "window_pid", None),
        hwnd=getattr(args, "window_handle", None),
    )
    window = DesktopWindow(info)
    window.stop_event = stop_event
    vision = GameVision()
    window.locator = vision.locator
    target_labels = getattr(args, "target_labels", None)
    describe_target = lambda target: _describe_target(target, target_labels)
    controls = ScreenControls(vision.locator) if args.play else None
    rounds = max(1, int(args.rounds)) if args.play else 1
    ten = args.play and getattr(args, "tenfold", False)
    completed = 0
    goal = rounds * (10 if ten else 1)
    if not getattr(args, "exact_planner", False):
        strategy = getattr(args, "strategy", DEFAULT_STRATEGY)
        algorithm = ALGORITHMS[getattr(args, "algorithm", DEFAULT_ALGORITHM)]
        discount = getattr(args, "discount", EARLY_DISCOUNT)
        description = f"早胜系数 {discount:g}" if strategy == "aggressive" else "优先降低平均步数"
        adaptive = "开" if getattr(args, "adaptive", True) else "关"
        log(f"求解算法 · {algorithm}，{STRATEGIES[strategy]}，{description}，智能加深{adaptive}。")
    log(f"已连接 {info.title}   ·   PID {info.pid}   ·   {info.width} × {info.height}")

    def update(**values):
        if on_progress:
            on_progress(values)

    last_offset = None
    for number in range(1, rounds + 1):
        planner = None
        moves = 0
        confirmed = 0
        retries = 0
        update(round=f"{completed} / {goal}" if args.play else "预览", step=0,
               hint="—", target="—", position="—", cleared=0)
        factor = 1
        if args.play:
            factor = _prepare_round(window, vision, controls, args, log, stop_event, update, number, ten, record)
            if record.data is not None:
                record.data["multiplier"] = factor
            if factor == 10 and not ten:
                goal += 9
                update(round=f"{completed} / {goal}")
        while True:
            update(status="同步棋盘")
            frame, current, hint = _read_live(
                window, vision, args, stop_event, confirmed=confirmed, controls=controls, factor=factor
            )
            if vision.offset != last_offset:
                last_offset = vision.offset
                x0, y0 = vision.click_point(Move(0, 0))
                log(f"已定位游戏面板，棋盘左上格中心为窗口坐标 ({x0}, {y0})。")
            state = GameState(current.board, current.rescued_mask, moves)
            if on_state:
                on_state(state)
            if has_won(state):
                if not args.play:
                    log("当前棋盘已形成七连线。")
                    return 0
                break
            clue = hint.clue
            update(hint=describe_target(clue), cleared=state.rescued_count, position="—", target="—")
            if controls and controls.read_remaining_count(frame) == 0:
                log("剩余解救次数为 0，自动游玩已停止。")
                record.finish("次数不足")
                return 0
            update(status="计算落点")
            started = time.perf_counter()
            if planner is None or planner.board != state.board:
                planner = _new_planner(state.board, args, stop_event, log)
            plan = planner.choose_move(state, clue)
            elapsed = time.perf_counter() - started
            record.decision(state, hint, plan, planner, elapsed, frame, vision)
            _check_stop(stop_event)
            update(status="复核画面")
            check, latest, latest_hint = _read_live(
                window, vision, args, stop_event, confirmed=confirmed, controls=controls, factor=factor
            )
            if latest_hint is None or _snapshot_key(latest, latest_hint) != _snapshot_key(state, hint):
                if record.data is not None:
                    record.mark("画面变化，未点击", persist=True, recheck=snapshot(vision, check, latest, latest_hint))
                retries += 1
                if retries >= 4:
                    raise VisionError("棋盘或提示反复变化，已丢弃过期建议。")
                log("棋盘或目标已变化，正在重新计算。")
                continue
            if controls and controls.read_remaining_count(check) == 0:
                log("剩余解救次数为 0，自动游玩已停止。")
                record.mark("次数不足，未点击")
                record.finish("次数不足")
                return 0
            move = plan.move
            selected = _validate_planned_move(latest, clue, move, describe_target)
            x, y = vision.click_point(move)
            position = f"({move.row + 1}, {move.col + 1})"
            update(position=position, target=describe_target(selected))
            log(f"建议 {position}   {describe_target(clue)} → {describe_target(selected)}"
                f"   ·   求解 {elapsed:.2f} 秒\n{_plan_summary(state, clue, plan)}")
            log(f"识别 {describe_target(clue)}   ·   图像分 {latest_hint.confidence:.3f}"
                f"   ·   分差 {latest_hint.margin:.3f}   ·   窗口坐标 ({x}, {y})")
            if not args.play:
                if plan.dominated:
                    log(_route_comparison(state, plan, describe_target))
                if clue == TargetType.YELLOW_JELLY_KING and plan.simulations:
                    comparison = _king_comparison(state, plan)
                    if comparison:
                        log(comparison)
                log("预览完成，未发送点击。")
                return 0

            _check_stop(stop_event)
            record.mark("尝试点击，未确认", click_at=now(), xy=[x,y],
                        recheck_score=latest_hint.confidence, recheck_margin=latest_hint.margin)
            try:
                window.click(x, y)
            except InputConflict as exc:
                record.mark("操作冲突，未点击", persist=True)
                retries += 1
                if retries >= 4:
                    raise VisionError(f"连续操作冲突，已停止。{exc}") from exc
                log(f"{exc} 将重新读取棋盘并计算。")
                continue
            retries = 0
            record.mark("已发送，未确认")
            update(status="确认去冰")
            changed = _verify_click(window, vision, check, state, clue, move, args, stop_event)
            state = apply_move(state, clue, move)
            moves += 1
            confirmed = state.rescued_mask
            record.mark("已解救", persist=True, verified_at=now(), changed=changed,
                        after=cells(confirmed), wins=lines(confirmed))
            if on_state:
                on_state(state)
            update(step=moves, cleared=state.rescued_count)
            log(f"解救成功   第 {number} 局 · 第 {moves} 步   {position} {describe_target(selected)}"
                f"   ·   新救 {len(changed)} 格   ·   累计 {state.rescued_count}/49 格")
            if has_won(state):
                break

        update(status="确认通关")
        end_frame, read = _wait_for_full_rescue(window, vision, 8.0, args.poll_interval, stop_event)
        if on_state:
            on_state(GameState(read.board, read.rescued_mask, moves))
        completed += factor
        update(cleared=CELL_COUNT, position="—", target="—", hint="—",
               round=f"{completed} / {goal}")
        if factor == 10:
            log(f"通关确认   折算进度 +10   ·   {completed}/{goal} 局")
        log(f"通关确认   第 {number}/{rounds} 局   ·   49 格全部去冰   ·   本次操作 {moves} 步")
        if record.data is not None:
            record.finish("胜利", final=snapshot(vision, end_frame, GameState(read.board, read.rescued_mask), None))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="自动识别并游玩弹弹堂3的解救啵咕小游戏")
    parser.add_argument("--window-title", default=None, help="目标窗口标题；操作台中可按PID/HWND选择")
    parser.add_argument("--pid", type=int, default=None, help="目标Windows进程PID")
    parser.add_argument("--hwnd", type=lambda value: int(value, 0), default=None, help="目标窗口句柄")
    parser.add_argument("--rounds", type=int, default=1, help="自动通关局数")
    parser.add_argument("--planner", choices=(*ALGORITHMS, "exact"), default=DEFAULT_ALGORITHM,
                        help="fast 经典前瞻，rollout 快速模拟，hybrid 精算混合，exact 全局精确")
    parser.add_argument("--discount", type=float, default=EARLY_DISCOUNT, help="早胜系数 0.5 至 0.999")
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True, help="候选接近时智能加深，最多五步")
    parser.add_argument("--strategy", choices=tuple(STRATEGIES), default=DEFAULT_STRATEGY, help="快速模式策略，aggressive 偏激进，conservative 偏保守")
    parser.add_argument("--play", action="store_true", help="发送真实点击；默认仅预览")
    parser.add_argument("--poll-interval", type=float, default=0.25, help="点击后检查间隔秒数")
    parser.add_argument("--verify-timeout", type=float, default=3.0, help="等待目标去冰的最长时间")
    parser.add_argument("--startup-timeout", type=float, default=5.0, help="等待棋盘/提示动画消失的时间")
    args = parser.parse_args()
    args.window_pid = args.pid
    args.window_handle = args.hwnd
    args.exact_planner = args.planner == "exact"
    args.algorithm = args.planner
    try:
        PlannerConfig(discount=args.discount)
    except ValueError as exc:
        parser.error(str(exc))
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
