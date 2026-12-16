"""Exact stochastic dynamic programming for a fixed Rescue Bogu board.

The clue is drawn uniformly from the remaining frozen cells. For
each state, Bellman recursion evaluates every distinct reachable rescued mask;
unlike Monte Carlo rollouts, the returned action is globally optimal for the
modeled expected-click objective. The state space can be very large.
"""

from __future__ import annotations

import threading

from .model import CELL_COUNT, Board, GameState, TargetType, has_won, legal_moves, move_effect
from .planner import PlanningResult, SearchCancelled


class ExactExpectedPlanner:
    """Compute exact expected rescue clicks for one immutable board."""

    def __init__(
        self,
        board: Board,
        stop_event: threading.Event | None = None,
        on_progress=None,
    ) -> None:
        self.board = board
        self.stop_event = stop_event
        self.on_progress = on_progress
        self.full_mask = (1 << CELL_COUNT) - 1
        self.class_masks = tuple(
            sum(1 << index for index, cell in enumerate(board.cells) if cell == target)
            for target in TargetType
        )
        self.effects = tuple(
            tuple(move_effect(board, index, clue) for index in range(CELL_COUNT))
            for clue in TargetType
        )
        self.values: dict[int, float] = {}
        self.states_evaluated = 0

    def choose_move(self, state: GameState, clue: TargetType | int) -> PlanningResult:
        if state.board != self.board:
            raise ValueError("exact planner cannot be reused with a different board")
        clue = TargetType(clue)
        actions = legal_moves(state, clue)
        if not actions:
            raise ValueError(f"no legal move for clue {clue.name}")

        for move in actions:
            if has_won(state.rescued_mask | self.effects[clue][move.index]):
                return PlanningResult(move, 1.0, 0, ((move, 1.0),))

        best_move = None
        best_value = float("inf")
        for move in actions:
            value = self._value(state.rescued_mask | self.effects[int(clue)][move.index])
            if best_move is None or value < best_value:
                best_move, best_value = move, value
                if best_value == 0.0:
                    break
        return PlanningResult(best_move, best_value + 1.0, 0, ((best_move, best_value + 1.0),))

    def expected_remaining_clicks(self, state: GameState) -> float:
        if state.board != self.board:
            raise ValueError("exact planner cannot be reused with a different board")
        return self._value(state.rescued_mask)

    def _value(self, rescued_mask: int) -> float:
        if has_won(rescued_mask):
            return 0.0
        cached = self.values.get(rescued_mask)
        if cached is not None:
            return cached

        self.states_evaluated += 1
        if self.states_evaluated & 4095 == 0:
            if self.stop_event is not None and self.stop_event.is_set():
                raise SearchCancelled("已收到停止请求；精确求解已取消，未发送点击。")
            if self.on_progress is not None and self.states_evaluated % 1_000_000 == 0:
                self.on_progress(self.states_evaluated)

        remaining_mask = self.full_mask ^ rescued_mask
        actionable: list[tuple[int, int, list[int]]] = []
        for clue_index, target_mask in enumerate(self.class_masks):
            count = (remaining_mask & target_mask).bit_count()
            if not count:
                continue
            if clue_index == int(TargetType.YELLOW_JELLY_KING):
                options_mask = remaining_mask
            else:
                options_mask = remaining_mask & (target_mask | self.class_masks[int(TargetType.YELLOW_JELLY_KING)])
            if options_mask:
                indexes = []
                while options_mask:
                    bit = options_mask & -options_mask
                    indexes.append(bit.bit_length() - 1)
                    options_mask ^= bit
                actionable.append((clue_index, count, indexes))

        if not actionable:
            return float("inf")

        expected_next_values = 0.0
        for clue_index, count, indexes in actionable:
            # Check every immediate win before pruning at a successor cost of 1.
            successors = {rescued_mask | self.effects[clue_index][i] for i in indexes}
            if any(has_won(mask) for mask in successors):
                continue
            best = float("inf")
            for next_mask in successors:
                value = self._value(next_mask)
                if value < best:
                    best = value
                    # Every non-winning successor needs at least one more click.
                    if best == 1.0:
                        break
            expected_next_values += count * best

        result = 1.0 + expected_next_values / remaining_mask.bit_count()
        self.values[rescued_mask] = result
        return result

