"""Seeded game and batch simulators for evaluating planner settings."""

from __future__ import annotations

from dataclasses import dataclass
import random
import statistics

from .model import Board, GameState, TargetType, apply_move, has_won, sample_clue
from .planner import DEFAULT_STRATEGY, Planner, PlannerConfig, STRATEGIES


@dataclass(frozen=True)
class GameResult:
    state: GameState
    won: bool


@dataclass(frozen=True)
class SimulationSummary:
    games: int
    wins: int
    win_rate: float
    average_moves: float
    median_moves: float
    min_moves: int
    max_moves: int


def play_game(
    planner: Planner,
    seed: int,
    board: Board | None = None,
    clue_weights: tuple[float, ...] | None = None,
) -> GameResult:
    rng = random.Random(seed)
    board = board or Board.random(rng)
    state = GameState(board)
    clue = sample_clue(state, rng, clue_weights)
    while not has_won(state):
        plan = planner.choose_move(state, clue)
        state = apply_move(state, clue, plan.move)
        if has_won(state):
            break
        clue = sample_clue(state, rng, clue_weights)
    return GameResult(state, has_won(state))


def simulate_games(
    games: int = 20,
    seed: int = 1,
    planner_config: PlannerConfig | None = None,
) -> SimulationSummary:
    if games < 1:
        raise ValueError("games must be at least 1")
    config = planner_config or PlannerConfig()
    planner = Planner(config)
    results = [play_game(planner, seed + game_index, clue_weights=config.clue_weights) for game_index in range(games)]
    move_counts = [result.state.moves for result in results]
    wins = sum(result.won for result in results)
    return SimulationSummary(
        games=games,
        wins=wins,
        win_rate=wins / games,
        average_moves=statistics.mean(move_counts),
        median_moves=statistics.median(move_counts),
        min_moves=min(move_counts),
        max_moves=max(move_counts),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simulate the Rescue Bogu planner")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rollouts", type=int, default=24)
    parser.add_argument("--candidate-limit", type=int, default=12)
    parser.add_argument("--strategy", choices=tuple(STRATEGIES), default=DEFAULT_STRATEGY)
    args = parser.parse_args()
    config = PlannerConfig(
        rollouts=args.rollouts,
        candidate_limit=args.candidate_limit,
        seed=args.seed,
        strategy=args.strategy,
    )
    print(simulate_games(args.games, args.seed, config))
