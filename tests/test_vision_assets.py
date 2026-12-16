import struct
import unittest
from pathlib import Path

import cv2
import numpy as np

from rescue_bogu.model import Move, TargetType
from rescue_bogu.vision import GameVision, VisionConfig


ASSETS = Path(__file__).parents[1] / "rescue_bogu" / "assets"


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"not a PNG image: {path}")
    return struct.unpack(">II", header[16:24])


class VisionAssetTests(unittest.TestCase):
    def test_seven_target_templates_exist_and_have_expected_size(self):
        for target in TargetType:
            path = ASSETS / f"{target.asset_key}.png"
            self.assertTrue(path.is_file(), path)
            self.assertEqual(png_size(path), (55, 55))

    def test_reference_hint_sample_exists(self):
        path = ASSETS / "hint_pink_rabbit_ears.png"
        self.assertTrue(path.is_file())
        self.assertEqual(png_size(path), (83, 88))

    def test_large_pink_rabbit_hint_sample_resolves_ambiguous_portrait(self):
        sample_path = ASSETS / "hints" / "pink_rabbit_ears_002.png"
        raw = np.fromfile(str(sample_path), dtype=np.uint8)
        sample = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        self.assertIsNotNone(sample)

        # Embed the labeled portrait into a noise background so the test
        # exercises read_hint's normal ROI and inactive-overlay checks.
        frame = np.random.default_rng(7).integers(80, 180, size=(628, 1000, 3), dtype=np.uint8)
        frame[164:286, 665:795] = sample
        hint = GameVision(VisionConfig()).read_hint(frame)

        self.assertEqual(hint.clue, TargetType.PINK_RABBIT_EARS)
        self.assertTrue(hint.confident)
        self.assertGreater(hint.margin, 0.08)

    def test_large_yellow_jelly_king_hint_sample_resolves_ambiguous_portrait(self):
        sample_path = ASSETS / "hints" / "yellow_jelly_king_001.png"
        raw = np.fromfile(str(sample_path), dtype=np.uint8)
        sample = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        self.assertIsNotNone(sample)

        frame = np.random.default_rng(8).integers(80, 180, size=(628, 1000, 3), dtype=np.uint8)
        frame[164:286, 665:795] = sample
        hint = GameVision(VisionConfig()).read_hint(frame)

        self.assertEqual(hint.clue, TargetType.YELLOW_JELLY_KING)
        self.assertTrue(hint.confident)
        self.assertGreater(hint.margin, 0.08)

    def test_large_red_white_head_hint_sample_resolves_ambiguous_portrait(self):
        sample_path = ASSETS / "hints" / "blue_helmet_red_stripe_001.png"
        raw = np.fromfile(str(sample_path), dtype=np.uint8)
        sample = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        self.assertIsNotNone(sample)

        frame = np.random.default_rng(9).integers(80, 180, size=(628, 1000, 3), dtype=np.uint8)
        frame[164:286, 665:795] = sample
        hint = GameVision(VisionConfig()).read_hint(frame)

        self.assertEqual(hint.clue, TargetType.BLUE_HELMET_RED_STRIPE)
        self.assertTrue(hint.confident)
        self.assertGreater(hint.margin, 0.08)

    def test_large_worker_hint_sample_resolves_ambiguous_portrait(self):
        sample_path = ASSETS / "hints" / "orange_cap_blue_face_002.png"
        raw = np.fromfile(str(sample_path), dtype=np.uint8)
        sample = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        self.assertIsNotNone(sample)

        frame = np.random.default_rng(10).integers(80, 180, size=(628, 1000, 3), dtype=np.uint8)
        frame[164:286, 665:795] = sample
        hint = GameVision(VisionConfig()).read_hint(frame)

        self.assertEqual(hint.clue, TargetType.ORANGE_CAP_BLUE_FACE)
        self.assertTrue(hint.confident)
        self.assertGreater(hint.margin, 0.08)

    def test_large_skull_hint_sample_overrides_worker_color_confusion(self):
        sample_path = ASSETS / "hints" / "shark_fin_gray_face_001.png"
        raw = np.fromfile(str(sample_path), dtype=np.uint8)
        sample = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        self.assertIsNotNone(sample)

        frame = np.random.default_rng(11).integers(80, 180, size=(628, 1000, 3), dtype=np.uint8)
        frame[164:286, 665:795] = sample
        hint = GameVision(VisionConfig()).read_hint(frame)

        self.assertEqual(hint.clue, TargetType.SHARK_FIN_GRAY_FACE)
        self.assertTrue(hint.confident)
        self.assertGreater(hint.margin, 0.08)

    def test_free_badge_does_not_affect_any_portrait(self):
        vision = GameVision(VisionConfig())
        frame = np.zeros((628, 1000, 3), dtype=np.uint8)
        badge = vision._read_image(ASSETS / "hints" / "shark_fin_gray_face_002.png")[88:, :48]
        for target in TargetType:
            samples = list((ASSETS / "hints").glob(f"{target.asset_key}_*.png"))
            self.assertTrue(samples, target)
            for path in samples:
                with self.subTest(sample=path.name):
                    portrait = cv2.resize(vision._read_image(path), (130, 122))
                    frame[164:286, 665:795] = portrait
                    frame[252:286, 665:713] = 0
                    plain = vision.read_hint(frame)
                    frame[252:286, 665:713] = badge
                    free = vision.read_hint(frame)
                    self.assertEqual(free.clue, target)
                    self.assertTrue(free.confident)
                    self.assertEqual(free.scores, plain.scores)

    def test_compressed_skull_and_worker_with_free_badge(self):
        vision = GameVision(VisionConfig())
        frame = np.zeros((628, 1000, 3), dtype=np.uint8)
        skull = vision._read_image(ASSETS / "hints" / "shark_fin_gray_face_002.png")
        worker = vision._read_image(ASSETS / "hints" / "orange_cap_blue_face_002.png")
        worker[88:, :48] = skull[88:, :48]
        for portrait, expected in [(skull, TargetType.SHARK_FIN_GRAY_FACE),
                                   (worker, TargetType.ORANGE_CAP_BLUE_FACE)]:
            shifted = cv2.warpAffine(portrait, np.float32([[1, 0, 2], [0, 1, -1]]), (130, 122))
            encoded = cv2.imencode(".jpg", shifted, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            frame[164:286, 665:795] = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            hint = vision.read_hint(frame)
            self.assertEqual(hint.clue, expected)
            self.assertTrue(hint.confident)
            self.assertGreater(hint.margin, 0.20)

    def test_badge_alone_cannot_trigger_a_move(self):
        frame = np.zeros((628, 1000, 3), dtype=np.uint8)
        vision = GameVision(VisionConfig())
        skull = vision._read_image(ASSETS / "hints" / "shark_fin_gray_face_002.png")
        frame[252:286, 665:713] = skull[88:, :48]
        self.assertFalse(vision.read_hint(frame).confident)

    def test_ui_guard_templates_exist(self):
        ui = ASSETS / "ui"
        for name in (
            "point_unchecked",
            "bound_checked",
            "confirm_button",
            "reset_text",
            "count_zero_glyph",
            "inactive_focus_prompt",
        ):
            self.assertTrue((ui / f"{name}.png").is_file())

    def test_paired_board_screenshots_distinguish_ice_from_rescued(self):
        fixture_dir = Path(__file__).parent / "fixtures"
        config = VisionConfig(
            reference_width=453,
            reference_height=444,
            first_cell_center_x=41.3,
            first_cell_center_y=38.5,
            cell_pitch_x=61.7,
            cell_pitch_y=61.6,
        )
        vision = GameVision(config)

        def read(name):
            raw = np.fromfile(str(fixture_dir / name), dtype=np.uint8)
            return vision.read_board(cv2.imdecode(raw, cv2.IMREAD_COLOR))

        rescued = read("board_all_rescued.png")
        iced = read("board_all_iced.png")
        self.assertEqual(rescued.rescued_mask.bit_count(), 49)
        self.assertEqual(iced.rescued_mask, 0)
        self.assertEqual(set(rescued.board.cells), set(TargetType))
        self.assertLess(max(rescued.ice_edge_densities), config.ice_min_top_center_edge_density)
        self.assertGreater(min(iced.ice_edge_densities), config.ice_min_top_center_edge_density)

    def test_full_window_curly_hair_hint_uses_saved_reference_sample(self):
        fixture = Path(__file__).parent / "fixtures" / "reset_dialog.png"
        raw = np.fromfile(str(fixture), dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        hint = GameVision().read_hint(frame)
        self.assertEqual(hint.clue, TargetType.CURLY_HAIR)
        self.assertGreater(hint.confidence, 0.9)

    def test_panel_crop_detects_iced_board_and_pink_rabbit_hint(self):
        fixture = Path(__file__).parent / "fixtures" / "remaining_count_15.png"
        raw = np.fromfile(str(fixture), dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        vision = GameVision()
        board = vision.read_board(frame)
        hint = vision.read_hint(frame)
        self.assertEqual(vision.config.reference_width, 907)
        self.assertEqual(board.rescued_mask, 0)
        self.assertEqual(hint.clue, TargetType.PINK_RABBIT_EARS)
        self.assertGreater(hint.confidence, 0.9)
        self.assertEqual(vision.click_point(Move(0, 0)), (71, 82))
        self.assertEqual(vision.scaled_point(vision.config.reset_button_point), (682, 207))


if __name__ == "__main__":
    unittest.main()
