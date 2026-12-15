"""Two-step route evaluation and full-game simulation for a fixed board."""

from __future__ import annotations

from functools import lru_cache
from threading import Event
from time import perf_counter

from .model import (
    CELL_COUNT,
    Board,
    GameState,
    Move,
    TargetType,
    WINNING_LINE_MASKS,
    has_won,
    legal_moves,
    move_effect,
)
from .planner import Planner, PlannerConfig, PlanningResult
from .rollout import FULL_MASK, RolloutPolicy

ALL_LINE_ROUTE_WEIGHT = 0.05
ROLLOUT_COUNT = 4 * 7 * 7
REFINEMENT_BUDGET = 90 * ROLLOUT_COUNT
ROLLOUT_SEED = 321
# Reserve time for table initialization, final ranking, cleanup and GUI updates.
FAST_SEARCH_SECONDS = 1.6


@lru_cache(maxsize=None)
def expected_line_clicks(
    counts: tuple[int, ...],
    kings: int,
    active_clues_mask: int | None = None,
) -> float:
    """Estimate clicks to clear one line under the currently active clues.

    Regular hints rescue their matching target, or a King if no matching target
    is on this line. A King hint can select any remaining line target. Hints
    that are active elsewhere on the board but cannot advance this line are
    represented as self-loops. The King remains a useful wildcard under every
    regular hint, so an empty ordinary class must *not* be counted as stalled
    while a King is still on the line.
    """

    counts = tuple(max(0, int(value)) for value in counts)
    if len(counts) != 6:
        raise ValueError("counts must contain six ordinary target counts")
    kings = max(0, int(kings))
    if sum(counts) + kings == 0:
        return 0.0

    if active_clues_mask is None:
        # Standalone count-only estimate. The board solver also knows the
        # positions of Kings and uses the spatial tables in rollout.py.
        active_clues_mask = 1 << int(TargetType.YELLOW_JELLY_KING)
        for index, count in enumerate(counts):
            if kings or count:
                active_clues_mask |= 1 << index

    active = tuple(index for index in range(7) if active_clues_mask & (1 << index))
    if not active:
        return float("inf")

    successor_values: list[float] = []
    unavailable = 0
    for clue_index in active:
        if clue_index < 6:
            if counts[clue_index]:
                successor = list(counts)
                successor[clue_index] -= 1
                successor_values.append(
                    expected_line_clicks(tuple(successor), kings, active_clues_mask)
                )
            elif kings:
                # Any ordinary target hint may rescue a King.
                successor_values.append(
                    expected_line_clicks(counts, kings - 1, active_clues_mask)
                )
            else:
                unavailable += 1
            continue

        # Under the King hint, take whichever line target gives the best
        # remaining line estimate. A King target is one legal choice too.
        king_successors: list[float] = []
        for target_index, count in enumerate(counts):
            if count:
                successor = list(counts)
                successor[target_index] -= 1
                king_successors.append(
                    expected_line_clicks(tuple(successor), kings, active_clues_mask)
                )
        if kings:
            king_successors.append(
                expected_line_clicks(counts, kings - 1, active_clues_mask)
            )
        if king_successors:
            successor_values.append(min(king_successors))
        else:
            unavailable += 1

    denominator = len(active) - unavailable
    if denominator <= 0:
        return float("inf")
    return (float(len(active)) + sum(successor_values)) / denominator


class FastLinePlanner:
    """Two-ply stochastic lookahead over all legal current moves."""

    def __init__(self, board: Board) -> None:
        self.board = board
        self.policy = RolloutPolicy(board)
        self._state_value_cache: dict[int, float] = {}
        self._response_cache: dict[tuple[int, TargetType], float] = {}

    def choose_move(self, state: GameState, clue: TargetType | int) -> PlanningResult:
        if state.board != self.board:
            raise ValueError("line planner cannot be reused with a different board")
        clue = TargetType(clue)
        actions = legal_moves(state, clue)
        if not actions:
            raise ValueError(f"no legal move for clue {clue.name}")

        dominated = self.policy.dominated_moves(FULL_MASK ^ state.rescued_mask, clue, actions)
        ranked: list[tuple[Move, float]] = []
        for move in actions:
            if move in dominated:
                continue
            next_mask = state.rescued_mask | move_effect(self.board, move.index, clue)
            if has_won(next_mask):
                score = 1.0
            else:
                # One click now, then average the best response over the
                # actually actionable next clue classes.
                clues = self.policy.active(FULL_MASK ^ next_mask)
                remaining_estimate = sum(
                    self._best_response_value(next_mask, next_clue)
                    for next_clue in clues
                ) / len(clues)
                score = 2.0 + remaining_estimate
            ranked.append((move, score))

        ranked.sort(key=lambda pair: (pair[1], pair[0]))
        best_move, best_score = ranked[0]
        return PlanningResult(best_move, best_score, 0, tuple(ranked), dominated=tuple(sorted(dominated)))

    def _best_response_value(self, rescued_mask: int, clue: TargetType) -> float:
        key = (rescued_mask, clue)
        cached = self._response_cache.get(key)
        if cached is not None:
            return cached

        state = GameState(self.board, rescued_mask)
        best = float("inf")
        for move in legal_moves(state, clue):
            next_mask = rescued_mask | move_effect(self.board, move.index, clue)
            value = 0.0 if has_won(next_mask) else self._state_value(next_mask)
            if value < best:
                best = value
                if best == 0.0:
                    break
        self._response_cache[key] = best
        return best

    def _state_value(self, rescued_mask: int) -> float:
        if has_won(rescued_mask):
            return 0.0
        cached = self._state_value_cache.get(rescued_mask)
        if cached is not None:
            return cached

        frozen = FULL_MASK ^ rescued_mask
        # Without Kings, absent classes only add self-loops to the seven-clue
        # tables. Remove their waiting time for the current active clue set.
        active = self.policy.active(frozen)
        scale = len(active) / len(TargetType)
        blocked = self.policy.finishing_cells(frozen)
        if blocked:
            # Count each winning clue once, even for several identical gaps.
            wins = sum(
                c == TargetType.YELLOW_JELLY_KING or bool(blocked & self.policy.classes[c])
                for c in active
            )
            if blocked == frozen or wins == len(active):
                return 1.0
            wait = len(active) / wins
            # Combine the direct wait and viable backup routes with a soft
            # minimum. An additional route must never increase the cost.
            backup = sum(
                (wait / (table[line & frozen] * scale)) ** 3
                for line, table in zip(WINNING_LINE_MASKS, self.policy.line_costs)
                if not line & blocked
            )
            value = max(1.0, wait / (1.0 + backup) ** (1.0 / 3.0))
            self._state_value_cache[rescued_mask] = value
            return value
        line_values = sorted(
            table[frozen & line] * scale
            for line, table in zip(WINNING_LINE_MASKS, self.policy.line_costs)
        )
        # Focus on the best route to any winning line while retaining some
        # pressure to preserve multiple backup routes.
        primary_route_cost = line_values[0] + 0.16 * line_values[1] + 0.05 * line_values[2]
        all_route_potential = sum(1.0 / (1.0 + value) for value in line_values)
        value = primary_route_cost - ALL_LINE_ROUTE_WEIGHT * all_route_potential
        self._state_value_cache[rescued_mask] = value
        return value


class HybridPlanner:
    """Use full-game rollouts for all legal moves and line analysis for close calls."""

    def __init__(self, board: Board, stop_event: Event | None = None) -> None:
        self.board = board
        self.line_planner = FastLinePlanner(board)
        self.rollout_planner = Planner(
            PlannerConfig(
                rollouts=ROLLOUT_COUNT,
                candidate_limit=CELL_COUNT,
                max_depth=CELL_COUNT,
                seed=ROLLOUT_SEED,
                refinement_budget=REFINEMENT_BUDGET,
            ),
            stop_event=stop_event,
            policy=self.line_planner.policy,
        )

    def choose_move(self, state: GameState, clue: TargetType | int) -> PlanningResult:
        if state.board != self.board:
            raise ValueError("hybrid planner cannot be reused with a different board")
        deadline = perf_counter() + FAST_SEARCH_SECONDS
        clue = TargetType(clue)
        for move in legal_moves(state, clue):
            if has_won(state.rescued_mask | move_effect(self.board, move.index, clue)):
                return PlanningResult(move, 1.0, 0, ((move, 1.0),))
        lines = self.line_planner.choose_move(state, clue)
        return self.rollout_planner.choose_move(state, clue, route_plan=lines, deadline=deadline)
