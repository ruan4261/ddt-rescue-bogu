"""Board-specific lookup tables for fast, legal full-game simulations."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .model import (
    BOARD_SIZE, Board, CELL_COUNT, Move, TargetType, WINNING_LINES, WINNING_LINE_MASKS, move_effect,
)


KING = TargetType.YELLOW_JELLY_KING
ALL_CLUES = tuple(TargetType)
FULL_MASK = (1 << CELL_COUNT) - 1


def _line_costs(board: Board, line: tuple[int, ...], outside: tuple[int, ...]) -> dict[int, float]:
    """Single-line heuristic with off-line counts held at the current position.

    Keys are sets of still-frozen cells using their actual board bits. Future
    crosses centered on this line count here. Off-line centers are evaluated
    by the full-board simulation, not assumed available in this approximation.
    """
    costs = {0: 0.0}
    for index in line:
        # Adding one bit to every previous subset gives a topological order.
        for previous in tuple(costs):
            frozen = previous | (1 << index)
            ordinary = [math.inf] * int(KING)
            weights = list(outside)
            wildcard = king_clue = math.inf
            bits = frozen
            while bits:
                bit = bits & -bits
                bits ^= bit
                pos = bit.bit_length() - 1
                target = board.cells[pos]
                weights[target] += 1
                single = costs[frozen ^ bit]
                if target == KING:
                    wildcard = min(wildcard, single)
                else:
                    ordinary[target] = min(ordinary[target], single)
                # A King clue works even on a line with no Kings.
                king_clue = min(king_clue, costs[frozen & ~move_effect(board, pos, KING)])

            # An unusable clue advances another line. Eliminate these self-loops.
            total = sum(weights) + weights[KING] * king_clue
            progressing = weights[KING]
            for weight, same_type in zip(weights, ordinary):
                best = min(same_type, wildcard)
                if best < math.inf:
                    total += weight * best
                    progressing += weight
            costs[frozen] = total / progressing
    return costs


class RolloutPolicy:
    """Greedy continuation policy. All masks here denote frozen cells."""

    def __init__(self, board: Board, frozen: int = FULL_MASK) -> None:
        self.board = board
        self.initial = frozen
        self.classes = tuple(
            sum(1 << i for i, cell in enumerate(board.cells) if cell == target)
            for target in TargetType
        )
        self.legal = tuple(
            FULL_MASK if clue == KING else self.classes[clue] | self.classes[KING]
            for clue in TargetType
        )
        self.line_costs = tuple(
            _line_costs(board, line, self.counts(frozen & ~mask))
            for line, mask in zip(WINNING_LINES, WINNING_LINE_MASKS)
        )
        # Stronger pressure on near-complete lines, with smaller contributions
        # from secondary routes. A completed line beats every other action.
        values = [
            {mask: (1.0 + cost) ** -3 if mask else math.inf for mask, cost in costs.items()}
            for costs in self.line_costs
        ]
        self.actions = {}
        for i in range(CELL_COUNT):
            for effect in (1 << i, move_effect(board, i, KING)):
                if effect in self.actions:
                    continue
                deltas = []
                for line, table in zip(WINNING_LINE_MASKS, values):
                    if line & effect:
                        gains = {m: table[m & ~effect] - v for m, v in table.items() if m}
                        deltas.append((line, gains))
                self.actions[effect] = tuple(deltas)

        self.options = []
        for clue in TargetType:
            options = []
            for i in range(CELL_COUNT):
                if self.legal[clue] & (1 << i):
                    effect = move_effect(board, i, clue)
                    options.append((1 << i, effect, self.actions[effect]))
            self.options.append(options)

    def counts(self, frozen: int) -> tuple[int, ...]:
        return tuple((mask & frozen).bit_count() for mask in self.classes)

    def distribution(self, frozen: int):
        return ((c, n) for c, n in zip(ALL_CLUES, self.counts(frozen)) if n)

    def active(self, frozen: int) -> tuple[TargetType, ...]:
        return tuple(c for c, _ in self.distribution(frozen))

    def finishing_cells(self, frozen: int) -> int:
        """Frozen ordinary cells whose clue already wins elsewhere.

        With one cell missing, its own clue or a King clue ends the game.
        Until then no cell of that type can clear, even via a cross. If the
        missing cell itself is a King, every clue wins.
        """
        if frozen.bit_count() > CELL_COUNT - (BOARD_SIZE - 1):
            return 0
        blocked = 0
        for line in WINNING_LINE_MASKS:
            missing = frozen & line
            if missing.bit_count() == 1:
                target = self.board.cells[missing.bit_length() - 1]
                if target == KING:
                    return frozen
                blocked |= self.classes[target]
        return blocked & frozen

    def dominated_moves(self, frozen: int, clue: TargetType, moves: Sequence[Move]) -> set[Move]:
        """Only compare ordinary moves after ruling out immediate wins.

        While waiting for a winning clue, moves of the same ordinary type
        are interchangeable on shared lines. A strict superset of live lines
        preserves all their progress and offers at least one more route.
        """
        if clue == KING:
            return set()
        blocked = self.finishing_cells(frozen)
        if not blocked:
            return set()
        live = [line for line in WINNING_LINE_MASKS if not line & blocked]
        routes = {
            m: {line for line in live if line & (1 << m.index)}
            for m in moves if self.board.cells[m.index] == clue
        }
        return {m for m, lines in routes.items() if any(lines < other for other in routes.values())}

    def advance(self, frozen: int, clue: TargetType) -> int:
        """Return the next frozen mask, or zero for any immediate victory."""
        blocked = self.finishing_cells(frozen)
        if blocked and (blocked == frozen or clue == KING or blocked & self.classes[clue]):
            return 0
        best_gain = -math.inf
        best_effect = 0
        for bit, effect, deltas in self.options[clue]:
            if not frozen & bit:
                continue
            gain = 0.0
            for line, table in deltas:
                if line & blocked:
                    continue
                gain += table[frozen & line]
            if gain == math.inf:
                return 0
            if gain > best_gain:
                best_gain = gain
                best_effect = effect
        return frozen & ~best_effect
