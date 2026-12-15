import random
import unittest

from rescue_bogu.model import (
    Board,
    GameState,
    Move,
    TargetType,
    apply_move,
    has_won,
    legal_moves,
    sample_clue,
)
from rescue_bogu.exact_planner import ExactExpectedPlanner
from rescue_bogu.line_planner import FastLinePlanner, HybridPlanner, expected_line_clicks
from rescue_bogu.planner import Planner, PlannerConfig
from rescue_bogu.simulator import play_game


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_rows([[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)])

    def test_detects_rows_columns_and_both_diagonals(self):
        self.assertTrue(has_won(sum(1 << i for i in range(7))))
        self.assertTrue(has_won(sum(1 << (i * 7) for i in range(7))))
        self.assertTrue(has_won(sum(1 << (i * 7 + i) for i in range(7))))
        self.assertTrue(has_won(sum(1 << (i * 7 + 6 - i) for i in range(7))))
        self.assertFalse(has_won(sum(1 << i for i in range(6))))

    def test_regular_clue_can_select_matching_target_or_king(self):
        rows = [[TargetType.CYAN_CREST_PINK_FACE] * 7 for _ in range(7)]
        rows[0][0] = TargetType.BLUE_HELMET_RED_STRIPE
        rows[0][1] = TargetType.CURLY_HAIR
        rows[0][2] = TargetType.YELLOW_JELLY_KING
        state = GameState(Board.from_rows(rows))
        self.assertEqual(legal_moves(state, TargetType.BLUE_HELMET_RED_STRIPE), (Move(0, 0), Move(0, 2)))
        rescued_king = apply_move(state, TargetType.BLUE_HELMET_RED_STRIPE, Move(0, 2))
        self.assertEqual(rescued_king.rescued_count, 1)

    def test_yellow_jelly_king_clue_can_select_any_target(self):
        state = GameState(self.board)
        self.assertEqual(len(legal_moves(state, TargetType.YELLOW_JELLY_KING)), 49)

    def test_rescuing_king_clears_cross_once(self):
        rows = [[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)]
        rows[3][3] = TargetType.YELLOW_JELLY_KING
        state = GameState(Board.from_rows(rows))
        after = apply_move(state, TargetType.YELLOW_JELLY_KING, Move(3, 3))
        expected = {(3, 3), (2, 3), (4, 3), (3, 2), (3, 4)}
        actual = {
            (i // 7, i % 7)
            for i in range(49)
            if after.is_rescued(i)
        }
        self.assertEqual(actual, expected)
        self.assertEqual(after.moves, 1)

    def test_king_cross_is_clipped_at_board_edge(self):
        rows = [[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)]
        rows[0][0] = TargetType.YELLOW_JELLY_KING
        after = apply_move(GameState(Board.from_rows(rows)), TargetType.YELLOW_JELLY_KING, Move(0, 0))
        self.assertEqual(after.rescued_count, 3)

    def test_rejects_illegal_move(self):
        state = GameState(self.board)
        with self.assertRaises(ValueError):
            apply_move(state, TargetType.CYAN_CREST_PINK_FACE, Move(0, 0))

    def test_rescued_cells_are_never_legal_again(self):
        state = GameState(self.board, rescued_mask=(1 << 0) | (1 << 1))
        for clue in (TargetType.BLUE_HELMET_RED_STRIPE, TargetType.YELLOW_JELLY_KING):
            self.assertNotIn(Move(0, 0), legal_moves(state, clue))
            self.assertNotIn(Move(0, 1), legal_moves(state, clue))
        next_state = apply_move(state, TargetType.BLUE_HELMET_RED_STRIPE, Move(0, 2))
        self.assertTrue(next_state.is_rescued(Move(0, 0)))
        self.assertTrue(next_state.is_rescued(Move(0, 1)))
        self.assertTrue(next_state.is_rescued(Move(0, 2)))


class PlannerAndSimulationTests(unittest.TestCase):
    def test_a_lone_king_is_rescuable_under_each_active_hint(self):
        self.assertEqual(expected_line_clicks((0, 0, 0, 0, 0, 0), 1), 1.0)

    def test_two_ply_planner_preserves_king_when_regular_targets_are_equivalent(self):
        rows = [[TargetType.CYAN_CREST_PINK_FACE] * 7 for _ in range(7)]
        rows[3][3] = TargetType.YELLOW_JELLY_KING
        board = Board.from_rows(rows)

        result = FastLinePlanner(board).choose_move(
            GameState(board), TargetType.CYAN_CREST_PINK_FACE
        )

        self.assertNotEqual(board.cells[result.move.index], TargetType.YELLOW_JELLY_KING)

    def test_all_line_tiebreak_preserves_the_seventh_row_route(self):
        rows = [
            [TargetType.YELLOW_JELLY_KING, TargetType.SHARK_FIN_GRAY_FACE, TargetType.CYAN_CREST_PINK_FACE,
             TargetType.BLUE_HELMET_RED_STRIPE, TargetType.CYAN_CREST_PINK_FACE, TargetType.YELLOW_JELLY_KING,
             TargetType.SHARK_FIN_GRAY_FACE],
            [TargetType.SHARK_FIN_GRAY_FACE, TargetType.SHARK_FIN_GRAY_FACE, TargetType.CURLY_HAIR,
             TargetType.BLUE_HELMET_RED_STRIPE, TargetType.CYAN_CREST_PINK_FACE, TargetType.CURLY_HAIR,
             TargetType.PINK_RABBIT_EARS],
            [TargetType.PINK_RABBIT_EARS, TargetType.CYAN_CREST_PINK_FACE, TargetType.ORANGE_CAP_BLUE_FACE,
             TargetType.PINK_RABBIT_EARS, TargetType.BLUE_HELMET_RED_STRIPE, TargetType.ORANGE_CAP_BLUE_FACE,
             TargetType.CURLY_HAIR],
            [TargetType.CURLY_HAIR, TargetType.BLUE_HELMET_RED_STRIPE, TargetType.PINK_RABBIT_EARS,
             TargetType.SHARK_FIN_GRAY_FACE, TargetType.SHARK_FIN_GRAY_FACE, TargetType.CYAN_CREST_PINK_FACE,
             TargetType.BLUE_HELMET_RED_STRIPE],
            [TargetType.ORANGE_CAP_BLUE_FACE, TargetType.YELLOW_JELLY_KING, TargetType.CURLY_HAIR,
             TargetType.CURLY_HAIR, TargetType.CYAN_CREST_PINK_FACE, TargetType.CURLY_HAIR,
             TargetType.YELLOW_JELLY_KING],
            [TargetType.BLUE_HELMET_RED_STRIPE, TargetType.CYAN_CREST_PINK_FACE,
             TargetType.BLUE_HELMET_RED_STRIPE, TargetType.CURLY_HAIR, TargetType.BLUE_HELMET_RED_STRIPE,
             TargetType.PINK_RABBIT_EARS, TargetType.CYAN_CREST_PINK_FACE],
            [TargetType.BLUE_HELMET_RED_STRIPE, TargetType.PINK_RABBIT_EARS,
             TargetType.PINK_RABBIT_EARS, TargetType.ORANGE_CAP_BLUE_FACE, TargetType.ORANGE_CAP_BLUE_FACE,
             TargetType.CURLY_HAIR, TargetType.ORANGE_CAP_BLUE_FACE],
        ]
        board = Board.from_rows(rows)
        # A partially rescued board where (4,3) and (7,3) tie on the three
        # best line costs but differ in the viability of the remaining routes.
        state = GameState(board, rescued_mask=0x8136F0411006)

        result = FastLinePlanner(board).choose_move(state, TargetType.PINK_RABBIT_EARS)

        self.assertEqual(result.move, Move(6, 2))
        self.assertEqual(HybridPlanner(board).choose_move(state, TargetType.PINK_RABBIT_EARS).move, Move(6, 2))

    def test_rollout_refinement_selects_the_center_double_diagonal(self):
        target = {
            "K": TargetType.YELLOW_JELLY_KING,
            "S": TargetType.SHARK_FIN_GRAY_FACE,
            "C": TargetType.CYAN_CREST_PINK_FACE,
            "B": TargetType.BLUE_HELMET_RED_STRIPE,
            "U": TargetType.CURLY_HAIR,
            "R": TargetType.PINK_RABBIT_EARS,
            "O": TargetType.ORANGE_CAP_BLUE_FACE,
        }
        rows = [
            [target[ch] for ch in row]
            for row in (
                "KSCBCKS",
                "SSUBCUR",
                "RCROBOU",
                "UBRSSCB",
                "OKUUCUK",
                "BCBUBRC",
                "BRROOUO",
            )
        ]
        board = Board.from_rows(rows)
        state = GameState(board, rescued_mask=0x9136F0411006)

        result = HybridPlanner(board).choose_move(state, TargetType.SHARK_FIN_GRAY_FACE)

        self.assertEqual(result.move, Move(3, 3))

    def test_exact_planner_returns_proven_one_click_win(self):
        rows = [[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)]
        state = GameState(Board.from_rows(rows), rescued_mask=sum(1 << i for i in range(6)))
        result = ExactExpectedPlanner(state.board).choose_move(state, TargetType.BLUE_HELMET_RED_STRIPE)
        self.assertEqual(result.move, Move(0, 6))
        self.assertEqual(result.expected_moves, 1.0)

    def test_planner_takes_immediate_winning_move(self):
        rows = [[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)]
        state = GameState(Board.from_rows(rows), rescued_mask=sum(1 << i for i in range(6)))
        result = Planner().choose_move(state, TargetType.BLUE_HELMET_RED_STRIPE)
        self.assertEqual(result.move, Move(0, 6))
        self.assertEqual(result.expected_moves, 1.0)
        self.assertTrue(has_won(apply_move(state, TargetType.BLUE_HELMET_RED_STRIPE, result.move)))

    def test_sampling_is_seeded_and_only_returns_actionable_clues(self):
        state = GameState(self._mixed_board())
        first = sample_clue(state, random.Random(42))
        second = sample_clue(state, random.Random(42))
        self.assertEqual(first, second)
        self.assertTrue(legal_moves(state, first))

    def test_seeded_simulation_wins(self):
        planner = Planner(PlannerConfig(rollouts=4, candidate_limit=5, max_depth=49, seed=7))
        result = play_game(planner, seed=11)
        self.assertTrue(result.won)
        self.assertTrue(has_won(result.state))

    @staticmethod
    def _mixed_board():
        return Board(tuple(TargetType(i % 7) for i in range(49)))


if __name__ == "__main__":
    unittest.main()
