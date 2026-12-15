import unittest

from rescue_bogu.line_planner import FastLinePlanner, expected_line_clicks
from rescue_bogu.model import Board, GameState, Move, TargetType, apply_move, has_won


class FastLinePlannerTests(unittest.TestCase):
    def test_expected_line_dp_base_cases(self):
        self.assertEqual(expected_line_clicks((0, 0, 0, 0, 0, 0), 0), 0.0)
        self.assertEqual(expected_line_clicks((1, 0, 0, 0, 0, 0), 0), 1.0)

    def test_fast_solver_takes_a_direct_seven_cell_win(self):
        board = Board.from_rows([[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)])
        state = GameState(board, rescued_mask=sum(1 << i for i in range(6)))
        result = FastLinePlanner(board).choose_move(state, TargetType.BLUE_HELMET_RED_STRIPE)
        self.assertEqual(result.move, Move(0, 6))
        self.assertTrue(has_won(apply_move(state, TargetType.BLUE_HELMET_RED_STRIPE, result.move)))

    def test_king_click_accounts_for_cross_blast(self):
        rows = [[TargetType.BLUE_HELMET_RED_STRIPE] * 7 for _ in range(7)]
        rows[3][3] = TargetType.YELLOW_JELLY_KING
        board = Board.from_rows(rows)
        result = FastLinePlanner(board).choose_move(GameState(board), TargetType.YELLOW_JELLY_KING)
        self.assertEqual(board.at(result.move.row, result.move.col), TargetType.YELLOW_JELLY_KING)
        self.assertEqual(apply_move(GameState(board), TargetType.YELLOW_JELLY_KING, result.move).rescued_count, 5)


if __name__ == "__main__":
    unittest.main()
