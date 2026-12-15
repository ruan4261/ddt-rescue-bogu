"""Monte Carlo lookahead planner for selecting the next cell."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import random
from threading import Event
from time import perf_counter

from .model import (
    GameState,
    Move,
    TargetType,
    has_won,
    legal_moves,
    move_effect,
)
from .rollout import FULL_MASK, KING, RolloutPolicy


class SearchCancelled(RuntimeError):
    """A pending calculation was stopped before it could return a move."""


@dataclass(frozen=True)
class PlannerConfig:
    """Search controls. Higher rollouts improve estimates at a time cost."""

    rollouts: int = 32
    max_depth: int = 49
    candidate_limit: int = 14
    seed: int = 1
    clue_weights: tuple[float, ...] | None = None
    refinement_budget: int = 0

    def __post_init__(self) -> None:
        if self.rollouts < 1:
            raise ValueError("rollouts must be at least 1")
        if self.refinement_budget < 0:
            raise ValueError("refinement_budget cannot be negative")
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if self.candidate_limit < 1:
            raise ValueError("candidate_limit must be at least 1")
        if self.clue_weights is not None and len(self.clue_weights) != 7:
            raise ValueError("clue_weights must contain seven values")


@dataclass(frozen=True)
class PlanningResult:
    move: Move
    expected_moves: float
    simulations: int
    candidate_estimates: tuple[tuple[Move, float], ...]
    candidate_samples: tuple[tuple[Move, int], ...] = ()
    time_limited: bool = False
    dominated: tuple[Move, ...] = ()
    route_scores: tuple[tuple[Move, float], ...] = ()
    finalists: tuple[Move, ...] = ()
    close: tuple[Move, ...] = ()
    costs: tuple[tuple[Move, tuple[int, ...]], ...] = field(default=(), repr=False, compare=False)


def _competitive(samples: dict[Move, list[int]], errors: float) -> list[Move]:
    """Keep moves close to the leader using paired differences as a noise estimate."""
    leader = min(samples, key=lambda m: sum(samples[m]))
    reference = samples[leader]
    count = len(reference)
    close = []
    for move, costs in samples.items():
        differences = [a - b for a, b in zip(costs, reference)]
        gap = sum(differences) / count
        variance = sum((d - gap) ** 2 for d in differences) / max(1, count - 1)
        if gap <= errors * math.sqrt(variance / count):
            close.append(move)
    return close


class Planner:
    """Compare candidates on the same future draws, up to the first win."""

    def __init__(
        self,
        config: PlannerConfig | None = None,
        stop_event: Event | None = None,
        *,
        policy: RolloutPolicy | None = None,
    ) -> None:
        self.config = config or PlannerConfig()
        self.stop_event = stop_event
        self.policy = policy

    def _tapes(self, rng: random.Random, count: int) -> list[list[float]]:
        depth = self.config.max_depth - 1
        tapes = [[rng.random() for _ in range(depth)] for _ in range(count)]
        # Stratify the first two future draws over all 49 ordered pairs.
        # Jitter within bins keeps the mapping valid for fewer active clues.
        if depth >= 2:
            for i in range(count - count % 49):
                a, b = divmod(i % 49, 7)
                tapes[i][0] = (a + tapes[i][0]) / 7
                tapes[i][1] = (b + tapes[i][1]) / 7
        return tapes

    def choose_move(
        self,
        state: GameState,
        clue: TargetType | int,
        forbidden_moves: set[int] | None = None,
        *,
        route_plan: PlanningResult | None = None,
        deadline: float = math.inf,
    ) -> PlanningResult:
        clue = TargetType(clue)
        forbidden = forbidden_moves or set()
        actions = [m for m in legal_moves(state, clue) if m.index not in forbidden]
        if not actions:
            raise ValueError(f"no legal move for clue {clue.name}")

        frozen = FULL_MASK ^ state.rescued_mask
        effects = {m: move_effect(state.board, m.index, clue) & frozen for m in actions}
        for move in actions:
            if has_won(state.rescued_mask | effects[move]):
                return PlanningResult(move, 1.0, 0, ((move, 1.0),))

        if self.policy is None or self.policy.board != state.board:
            self.policy = RolloutPolicy(state.board)
        policy = self.policy
        dominated = policy.dominated_moves(frozen, clue, actions)
        actions = [m for m in actions if m not in dominated]
        if route_plan is not None:
            order = {m: rank for rank, (m, _) in enumerate(route_plan.candidate_estimates)}
            actions.sort(key=lambda m: order.get(m, len(order)))
        elif len(actions) > self.config.candidate_limit:
            def gain(m: Move) -> float:
                effect = move_effect(state.board, m.index, clue)
                return sum(table[frozen & line] for line, table in policy.actions[effect])
            actions.sort(key=gain, reverse=True)

        # Even a custom simulation limit may not discard a King cross.
        candidates = [
            m for rank, m in enumerate(actions)
            if rank < self.config.candidate_limit or (clue == KING and state.board.cells[m.index] == KING)
        ]
        # Restart for each decision so preview and auto-play use identical draws.
        rng = random.Random(self.config.seed)
        samples = {m: [] for m in candidates}
        transitions: dict[tuple[int, TargetType], int] = {}
        tapes = self._tapes(rng, self.config.rollouts)
        finished = self._simulate(policy, frozen, effects, samples, tapes, transitions, deadline)
        if not samples[candidates[0]]:
            # Not even one complete block. Return the route choice without
            # inventing a simulation mean from an uneven or empty sample.
            if route_plan is None or route_plan.move not in candidates:
                raise SearchCancelled("求解超时，未完成首批模拟。")
            return replace(route_plan, time_limited=True, dominated=tuple(sorted(dominated)),
                           route_scores=route_plan.candidate_estimates)
        finalists = samples
        if finished and self.config.refinement_budget and len(candidates) > 1:
            keep = set(_competitive(samples, errors=2.5))
            # Always compare every King center and the best single-cell option
            # on the larger common sample, even if the first batch was noisy.
            if clue == KING:
                keep.update(m for m in candidates if state.board.cells[m.index] == KING)
                singles = [m for m in candidates if state.board.cells[m.index] != KING]
                if singles:
                    keep.add(min(singles, key=lambda m: sum(samples[m])))
            finalists = {m: samples[m] for m in candidates if m in keep}
            batches = min(15, self.config.refinement_budget // (len(finalists) * len(tapes)))
            if len(finalists) > 1 and batches:
                extra = self._tapes(rng, batches * len(tapes))
                finished = self._simulate(policy, frozen, effects, finalists, extra, transitions, deadline)

        means = {m: sum(costs) / len(costs) for m, costs in samples.items()}
        ranked = sorted(means.items(), key=lambda pair: pair[1])
        best = min(finalists, key=means.get)
        close = [best]
        if route_plan is not None:
            # Within the sampling noise prefer more actual clears, then route order.
            close = _competitive(finalists, errors=1.0)
            best = max(close, key=lambda m: effects[m].bit_count())
        return PlanningResult(
            best, means[best], len(samples[best]), tuple(ranked),
            tuple((m, len(samples[m])) for m in candidates),
            time_limited=not finished,
            dominated=tuple(sorted(dominated)),
            route_scores=route_plan.candidate_estimates if route_plan else (),
            finalists=tuple(finalists), close=tuple(close),
            costs=tuple((m, tuple(costs)) for m, costs in samples.items()),
        )

    def _simulate(
        self,
        policy: RolloutPolicy,
        frozen: int,
        effects: dict[Move, int],
        samples: dict[Move, list[int]],
        tapes: list[list[float]],
        transitions: dict[tuple[int, TargetType], int],
        deadline: float,
    ) -> bool:
        starts = [(frozen ^ effects[move], costs) for move, costs in samples.items()]
        initial = len(starts[0][1])
        for index, tape in enumerate(tapes):
            if self.stop_event is not None and self.stop_event.is_set():
                raise SearchCancelled("求解已取消，未发送点击。")
            if perf_counter() >= deadline:
                # Discard a partial stratum so the early clue pairs are not
                # overrepresented. Previous stages are already balanced.
                cutoff = initial + index - index % 49
                for _, costs in starts:
                    del costs[cutoff:]
                return False
            for mask, costs in starts:
                for step, draw in enumerate(tape, 2):
                    clues = policy.active(mask)
                    if self.config.clue_weights is None:
                        hint = clues[int(draw * len(clues))]
                    else:
                        hint = self._weighted_clue(clues, draw)
                    key = (mask, hint)
                    after = transitions.get(key)
                    if after is None:
                        after = transitions[key] = policy.advance(mask, hint)
                    if not after:
                        costs.append(step)
                        break
                    mask = after
                else:
                    costs.append(self.config.max_depth + 1)
        return True

    def _weighted_clue(self, clues: tuple[TargetType, ...], draw: float) -> TargetType:
        weights = self.config.clue_weights
        assert weights is not None
        total = sum(max(0.0, weights[c]) for c in clues)
        if not total:
            return clues[int(draw * len(clues))]
        threshold = draw * total
        for c in clues:
            threshold -= max(0.0, weights[c])
            if threshold < 0:
                return c
        return clues[-1]
