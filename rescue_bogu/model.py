"""Game rules and immutable state types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import random
from typing import Sequence


BOARD_SIZE = 7
CELL_COUNT = BOARD_SIZE * BOARD_SIZE


class TargetType(IntEnum):
    """Six ordinary target kinds and the universal King target."""

    BLUE_HELMET_RED_STRIPE = 0
    CYAN_CREST_PINK_FACE = 1
    ORANGE_CAP_BLUE_FACE = 2
    SHARK_FIN_GRAY_FACE = 3
    CURLY_HAIR = 4
    PINK_RABBIT_EARS = 5
    YELLOW_JELLY_KING = 6

    @property
    def label(self) -> str:
        return (
            "蓝盔红带",
            "青冠粉脸",
            "橙帽蓝脸",
            "鲨鳍灰脸",
            "卷毛",
            "粉兔耳",
            "黄果冻（国王）",
        )[int(self)]

    @property
    def asset_key(self) -> str:
        """Stable visual-feature name used by templates and calibration samples."""

        return (
            "blue_helmet_red_stripe",
            "cyan_crest_pink_face",
            "orange_cap_blue_face",
            "shark_fin_gray_face",
            "curly_hair",
            "pink_rabbit_ears",
            "yellow_jelly_king",
        )[int(self)]


@dataclass(frozen=True)
class Board:
    """A fixed 7x7 board, stored row-major as target type integers."""

    cells: tuple[TargetType, ...]

    def __post_init__(self) -> None:
        if len(self.cells) != CELL_COUNT:
            raise ValueError(f"board must contain exactly {CELL_COUNT} cells")
        object.__setattr__(self, "cells", tuple(TargetType(cell) for cell in self.cells))

    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[int | TargetType]]) -> "Board":
        if len(rows) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in rows):
            raise ValueError("board rows must have shape 7x7")
        return cls(tuple(TargetType(cell) for row in rows for cell in row))

    @classmethod
    def random(cls, rng: random.Random) -> "Board":
        return cls(tuple(TargetType(rng.randrange(7)) for _ in range(CELL_COUNT)))

    def at(self, row: int, col: int) -> TargetType:
        _check_coordinate(row, col)
        return self.cells[row * BOARD_SIZE + col]

    def rows(self) -> tuple[tuple[TargetType, ...], ...]:
        return tuple(
            self.cells[row * BOARD_SIZE : (row + 1) * BOARD_SIZE]
            for row in range(BOARD_SIZE)
        )


@dataclass(frozen=True, order=True)
class Move:
    """A cell selection. Coordinates are zero-based internally."""

    row: int
    col: int

    def __post_init__(self) -> None:
        _check_coordinate(self.row, self.col)

    @property
    def index(self) -> int:
        return self.row * BOARD_SIZE + self.col


@dataclass(frozen=True)
class GameState:
    board: Board
    rescued_mask: int = 0
    moves: int = 0

    def __post_init__(self) -> None:
        if self.rescued_mask < 0 or self.rescued_mask >> CELL_COUNT:
            raise ValueError("rescued_mask contains cells outside the board")
        if self.moves < 0:
            raise ValueError("moves cannot be negative")

    def is_rescued(self, move_or_index: Move | int) -> bool:
        index = move_or_index.index if isinstance(move_or_index, Move) else move_or_index
        if not 0 <= index < CELL_COUNT:
            raise IndexError("cell index outside board")
        return bool(self.rescued_mask & (1 << index))

    @property
    def rescued_count(self) -> int:
        return self.rescued_mask.bit_count()


def _check_coordinate(row: int, col: int) -> None:
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"coordinate must be within 0..{BOARD_SIZE - 1}")


def winning_lines() -> tuple[tuple[int, ...], ...]:
    """Return the 7 rows, 7 columns, and two full-length diagonals."""

    lines: list[tuple[int, ...]] = []
    lines.extend(tuple(row * BOARD_SIZE + col for col in range(BOARD_SIZE)) for row in range(BOARD_SIZE))
    lines.extend(tuple(row * BOARD_SIZE + col for row in range(BOARD_SIZE)) for col in range(BOARD_SIZE))
    lines.append(tuple(i * BOARD_SIZE + i for i in range(BOARD_SIZE)))
    lines.append(tuple(i * BOARD_SIZE + (BOARD_SIZE - 1 - i) for i in range(BOARD_SIZE)))
    return tuple(lines)


WINNING_LINES = winning_lines()
WINNING_LINE_MASKS = tuple(sum(1 << index for index in line) for line in WINNING_LINES)


def _cross_mask(index: int) -> int:
    row, col = divmod(index, BOARD_SIZE)
    return sum(
        1 << (r * BOARD_SIZE + c)
        for r, c in ((row, col), (row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE
    )


CROSS_MASKS = tuple(_cross_mask(i) for i in range(CELL_COUNT))


def move_effect(board: Board, index: int, clue: TargetType) -> int:
    """Cells covered by a legal click, including any already clear neighbors."""
    if clue == TargetType.YELLOW_JELLY_KING and board.cells[index] == clue:
        return CROSS_MASKS[index]
    return 1 << index


def has_won(state_or_mask: GameState | int) -> bool:
    mask = state_or_mask.rescued_mask if isinstance(state_or_mask, GameState) else state_or_mask
    return any(mask & line_mask == line_mask for line_mask in WINNING_LINE_MASKS)


def legal_moves(state: GameState, clue: TargetType | int) -> tuple[Move, ...]:
    clue = TargetType(clue)
    moves: list[Move] = []
    for index, target in enumerate(state.board.cells):
        if state.is_rescued(index):
            continue
        if clue == TargetType.YELLOW_JELLY_KING or target == clue or target == TargetType.YELLOW_JELLY_KING:
            moves.append(Move(index // BOARD_SIZE, index % BOARD_SIZE))
    return tuple(moves)


def apply_move(state: GameState, clue: TargetType | int, move: Move) -> GameState:
    """Apply a legal selection; a King-on-King prompt clears an orthogonal cross."""

    clue = TargetType(clue)
    if move not in legal_moves(state, clue):
        raise ValueError(f"illegal move {move} for clue {clue.name}")

    rescued = move_effect(state.board, move.index, clue)
    return GameState(state.board, state.rescued_mask | rescued, state.moves + 1)


def clue_counts(state: GameState) -> tuple[int, ...]:
    """A prompt is drawn from frozen cells, independently of wildcard legality."""
    counts = [0] * len(TargetType)
    for i, target in enumerate(state.board.cells):
        if not state.is_rescued(i):
            counts[target] += 1
    return tuple(counts)


def available_clues(state: GameState) -> tuple[TargetType, ...]:
    counts = clue_counts(state)
    return tuple(clue for clue in TargetType if counts[clue])


def sample_clue(
    state: GameState,
    rng: random.Random,
    weights: Sequence[float] | None = None,
) -> TargetType:
    """Each frozen cell contributes one ticket, optionally weighted by type."""
    counts = clue_counts(state)
    if not any(counts):
        raise ValueError("no cells remain to rescue")
    if weights is not None and len(weights) != len(TargetType):
        raise ValueError("weights must contain seven values")
    return draw_clue(counts, rng.random(), weights)


def draw_clue(counts, draw, weights=None):
    tickets = counts if weights is None else tuple(n * max(0, w) for n, w in zip(counts, weights))
    if not sum(tickets):
        tickets = counts
    threshold = draw * sum(tickets)
    for i, n in enumerate(tickets):
        threshold -= n
        if threshold < 0:
            return TargetType(i)
    raise ValueError("no frozen cell for this draw")
