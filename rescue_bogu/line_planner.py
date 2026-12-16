"""Three-step route evaluation and full-game simulation for a fixed board."""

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
from .planner import Planner, PlannerConfig, PlanningResult, SearchCancelled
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
        # With no off-line cells and no spatial effects every draw advances.
        return float(sum(counts) + kings)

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

    denominator = frozen.bit_count() - unavailable
    if denominator <= 0:
        return float("inf")
    return (float(frozen.bit_count()) + sum(successor_values)) / denominator


class FastLinePlanner:
    """Expand every current move, two promising replies per hint, then all third moves."""

    def __init__(self, board: Board, stop_event: Event | None = None) -> None:
        self.board = board
        self.stop_event = stop_event
        self.policy = RolloutPolicy(board)
        self._state_value_cache = {}
        self._third_cache = {}
        self.replies = {}

    def choose_move(self, state: GameState, clue: TargetType | int) -> PlanningResult:
        if state.board != self.board:
            raise ValueError("line planner cannot be reused with a different board")
        clue = TargetType(clue)
        actions = legal_moves(state, clue)
        if not actions:
            raise ValueError(f"no legal move for clue {clue.name}")
        frozen = FULL_MASK ^ state.rescued_mask
        for move in actions:
            if has_won(state.rescued_mask | move_effect(self.board, move.index, clue)):
                return PlanningResult(move, 1.0, 0, ((move, 1.0),))
        if self.policy.initial != frozen:
            self.policy = RolloutPolicy(self.board, frozen)
            self._state_value_cache.clear()
            self._third_cache.clear()
        self.replies.clear()
        dominated = self.policy.dominated_moves(frozen, clue, actions)
        ranked = []
        for move in actions:
            if self.stop_event is not None and self.stop_event.is_set():
                raise SearchCancelled("求解已取消，未发送点击。")
            if move in dominated:
                continue
            remaining = frozen & ~move_effect(self.board, move.index, clue)
            value = sum(n * self._reply(remaining, c)
                        for c, n in self.policy.distribution(remaining))
            ranked.append((move, 2.0 + value / remaining.bit_count()))
        ranked.sort(key=lambda pair: (pair[1], pair[0]))
        best_move, best_score = ranked[0]
        return PlanningResult(best_move, best_score, 0, tuple(ranked), dominated=tuple(sorted(dominated)))

    def _successors(self, frozen, clue):
        for bit, effect, _ in self.policy.options[clue]:
            if frozen & bit:
                after = frozen & ~effect
                yield self._state_value(FULL_MASK ^ after), after

    def _reply(self, frozen, clue):
        choices = sorted(self._successors(frozen, clue))
        if choices[0][0] == 0:
            self.replies[frozen, clue] = 0
            return 0.0
        score, best = min((self._third_step(after), after) for _, after in choices[:2])
        self.replies[frozen, clue] = best
        return score

    def _third_step(self, frozen):
        if frozen not in self._third_cache:
            total = sum(n * min(value for value, _ in self._successors(frozen, c))
                        for c, n in self.policy.distribution(frozen))
            self._third_cache[frozen] = 1.0 + total / frozen.bit_count()
        return self._third_cache[frozen]

    def _state_value(self, rescued_mask: int) -> float:
        if has_won(rescued_mask):
            return 0.0
        cached = self._state_value_cache.get(rescued_mask)
        if cached is not None:
            return cached

        frozen = FULL_MASK ^ rescued_mask
        blocked = self.policy.finishing_cells(frozen)
        if blocked:
            # Count each winning clue once, even for several identical gaps.
            wins = sum(n for c, n in self.policy.distribution(frozen)
                       if c == TargetType.YELLOW_JELLY_KING or blocked & self.policy.classes[c])
            if blocked == frozen or wins == frozen.bit_count():
                return 1.0
            wait = frozen.bit_count() / wins
            # Combine the direct wait and viable backup routes with a soft
            # minimum. An additional route must never increase the cost.
            backup = sum(
                (wait / (table[line & frozen])) ** 3
                for line, table in zip(WINNING_LINE_MASKS, self.policy.line_costs)
                if not line & blocked
            )
            value = max(1.0, wait / (1.0 + backup) ** (1.0 / 3.0))
            self._state_value_cache[rescued_mask] = value
            return value
        line_values = sorted(
            table[frozen & line]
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
    """Compare all legal moves with a configurable objective and three-ply tiebreak."""

    def __init__(self, board: Board, stop_event: Event | None = None, *, strategy="aggressive") -> None:
        self.board = board
        self.line_planner = FastLinePlanner(board, stop_event)
        self.rollout_planner = Planner(
            PlannerConfig(
                rollouts=ROLLOUT_COUNT,
                candidate_limit=CELL_COUNT,
                max_depth=CELL_COUNT,
                seed=ROLLOUT_SEED,
                strategy=strategy,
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
        self.rollout_planner.policy = self.line_planner.policy
        return self.rollout_planner.choose_move(state, clue, route_plan=lines, deadline=deadline,
                                                replies=self.line_planner.replies)
