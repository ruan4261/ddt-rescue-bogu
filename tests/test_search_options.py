import math
from unittest import TestCase
from unittest.mock import patch

from rescue_bogu.line_planner import ContinuationSearch, HybridPlanner
from rescue_bogu.model import Board, GameState, Move, TargetType, has_won, move_effect
from rescue_bogu.planner import ALGORITHMS, Planner, PlannerConfig
from rescue_bogu.records import analyze
from rescue_bogu.rollout import FULL_MASK


class SearchOptionsTests(TestCase):
    # A column with two ordinary gaps and a King. The other King is off the route.
    board = Board(tuple(map(int, "5035515" "4262143" "2253514" "0563350"
                                "2510553" "0264036" "5001123")))
    state = GameState(board, sum(1 << i for i in (16, 44, 23, 9)), 4)
    clue = TargetType.CURLY_HAIR

    def test_hybrid_probability_matches_exhaustive_two_draws(self):
        planner = HybridPlanner(self.board, algorithm="hybrid", strategy="aggressive", discount=.935)
        result = planner.choose_move(self.state, self.clue)
        policy = planner.line_planner.policy

        def reference(frozen, depth):
            if has_won(FULL_MASK ^ frozen):
                return 1
            if depth == 0:
                return 0
            return sum(count * max(reference(frozen & ~effect, depth - 1)
                                   for bit, effect, _ in policy.options[hint] if bit & frozen)
                       for hint, count in policy.distribution(frozen)) / frozen.bit_count()

        self.assertEqual(len(result.short_wins), 6)
        for move, probability in result.short_wins:
            mask = policy.initial & ~move_effect(self.board, move.index, self.clue)
            self.assertAlmostEqual(probability, reference(mask, 2))
        self.assertAlmostEqual(dict(result.short_wins)[Move(5, 2)], .0628964, places=6)
        report = analyze(self.state, self.clue, result, planner)
        self.assertEqual(report["algorithm"], "精算混合")
        self.assertEqual(report["early_discount"], .935)
        leader = next(r for r in report["candidates"] if r["cell"] == report["leader"])
        for row in report["candidates"]:
            self.assertIsNotNone(row["short_win"])
            self.assertAlmostEqual(row["early"], sum(.935**(n-1) for n in row["samples"]) / row["count"])
            if row["finalist"]:
                self.assertAlmostEqual(row["paired"]["gap"], leader["early"] - row["early"])

    def test_only_cross_wins_and_last_king_disappears(self):
        board = Board((0, 6, 0) + (1,) * 46)
        planner = HybridPlanner(board)
        search = ContinuationSearch(planner.line_planner, planner.rollout_planner.config)
        frozen = FULL_MASK ^ (15 << 3)
        self.assertAlmostEqual(search.one_draw_win(frozen), 1/45)
        self.assertEqual(search.one_draw_win(frozen ^ 2), 0)

    def test_discount_changes_ranking_without_global_state(self):
        samples = {Move(0, 0): [6, 16], Move(0, 1): [10, 10]}
        for discount, expected in ((.88, 0), (.95, 1), (.88, 0)):
            scores = Planner(PlannerConfig(strategy="aggressive", discount=discount))._scores(samples)
            self.assertEqual(max(scores, key=lambda m: sum(scores[m])).col, expected)
        for bad in (0, 1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                PlannerConfig(discount=bad)

    def test_adaptive_search_replays_equal_batches_and_handles_timeout(self):
        for limited in (False, True):
            planner = HybridPlanner(self.board, adaptive=True)
            original = planner.rollout_planner._simulate
            calls = []

            def simulate(policy, frozen, effects, samples, tapes, transitions, *args):
                calls.append((len(tapes), any(len(k) == 3 and k[0] == 4 for k in transitions)))
                if limited and len(calls) == 2:
                    return False
                return original(policy, frozen, effects, samples, tapes, transitions, *args)

            with patch.object(planner.rollout_planner, "_simulate", side_effect=simulate), \
                    patch("rescue_bogu.line_planner.FAST_SEARCH_SECONDS", 30):
                plan = planner.choose_move(self.state, self.clue)
            self.assertEqual(calls[:2], [(196, False), (196, True)])
            self.assertEqual(plan.deepened, not limited)
            self.assertEqual(plan.depth_limited, limited)
            self.assertEqual({dict(plan.candidate_samples)[m] for m in plan.finalists}, {plan.simulations})
            if limited:
                self.assertEqual(plan.costs, HybridPlanner(self.board, adaptive=False).choose_move(self.state, self.clue).costs)

    def test_fifth_pass_only_when_still_close_and_never_mixes_incomplete_samples(self):
        for scenario in ("clear", "tie", "timeout"):
            planner = HybridPlanner(self.board)
            config = planner.rollout_planner.config
            self.assertEqual((config.algorithm, config.strategy, config.adaptive), ("hybrid", "conservative", True))
            depths = []

            def simulate(policy, frozen, effects, samples, tapes, transitions, *args):
                depth = max(k[0] for k in transitions if len(k) == 3)
                depths.append(depth)
                for i, costs in enumerate(samples.values()):
                    if depth == 5 and scenario == "timeout":
                        costs.append(25)
                        return False
                    n = 9 if depth == 3 else 5 + (i if scenario == "clear" else 0) if depth == 4 else 7
                    costs.extend([n] * len(tapes))
                return True

            with patch.object(planner.rollout_planner, "_simulate", side_effect=simulate), \
                    patch("rescue_bogu.line_planner.FAST_SEARCH_SECONDS", 30):
                result = planner.choose_move(self.state, self.clue)
            self.assertEqual(5 in depths, scenario != "clear")
            self.assertEqual(result.depth, 5 if scenario == "tie" else 4)
            self.assertEqual(result.depth_limited, scenario == "timeout")
            self.assertEqual(result.expected_moves, 7 if scenario == "tie" else 5)
            self.assertEqual({len(v) for m, v in result.costs}, {result.simulations})
            self.assertEqual(analyze(self.state, self.clue, result, planner)["depth"], result.depth)

    def test_fifth_step_policy_used_by_simulations(self):
        state = GameState(self.board)
        planner = HybridPlanner(self.board)
        policy = planner.line_planner.policy
        effects = {Move(0, 0): 1}
        samples = {Move(0, 0): []}
        transitions = {(2, FULL_MASK ^ 1, 0): FULL_MASK ^ 3,
                       (3, FULL_MASK ^ 3, 0): FULL_MASK ^ 7,
                       (4, FULL_MASK ^ 7, 0): FULL_MASK ^ 15,
                       (5, FULL_MASK ^ 15, 0): 0}
        planner.rollout_planner._simulate(policy, FULL_MASK, effects, samples,
                                          [[0.] * 6], transitions, {}, math.inf)
        self.assertEqual(samples[Move(0, 0)], [5])

    def test_immediate_win_bypasses_extra_work(self):
        state = GameState(self.board, 63)
        for name in ALGORITHMS:
            result = HybridPlanner(self.board, algorithm=name, adaptive=True).choose_move(state, 5)
            self.assertEqual(result.move.index, 6)
            self.assertFalse(result.deepened)
            self.assertFalse(result.short_wins)
            self.assertEqual(result.simulations, 0)
