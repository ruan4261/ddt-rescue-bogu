"""Computer-vision parsing for the fixed 7x7 Rescue Bogu panel.

The game renders target names as pictures, so target recognition uses image
templates and color histograms. Ice detection uses the crystal rim and edges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .model import BOARD_SIZE, Board, GameState, TargetType, move_effect


ASSET_DIR = Path(__file__).with_name("assets")


class VisionError(RuntimeError):
    """Raised when frame geometry or image data cannot be parsed."""


class InputConflict(VisionError):
    """Foreground or pointer changed before sending any input."""


@dataclass(frozen=True)
class BoardRead:
    board: Board
    rescued_mask: int
    target_confidences: tuple[float, ...]
    ice_edge_densities: tuple[float, ...] = ()


@dataclass(frozen=True)
class HintRead:
    clue: TargetType
    confidence: float
    margin: float
    scores: tuple[tuple[TargetType, float], ...]
    confident: bool


@dataclass(frozen=True)
class VisionConfig:
    """Coordinates are relative to the supplied 1000x628 game-window frame."""

    reference_width: int = 1000
    reference_height: int = 628
    first_cell_center_x: float = 122.0
    first_cell_center_y: float = 176.0
    cell_pitch_x: float = 61.7
    cell_pitch_y: float = 61.5
    cell_crop_width: int = 55
    cell_crop_height: int = 55
    cell_search_width: int = 65
    cell_search_height: int = 65
    hint_box: tuple[int, int, int, int] = (665, 164, 795, 286)
    ice_min_top_center_edge_density: float = 0.145
    hint_min_score: float = 0.45
    hint_min_margin: float = 0.08
    cell_min_score: float = 0.35
    reset_button_point: tuple[int, int] = (733, 301)
    reset_confirm_point: tuple[int, int] = (426, 372)


CLIENT_CONFIG = replace(VisionConfig(), reference_height=600, first_cell_center_y=148.0,
                        hint_box=(665, 136, 795, 258), reset_button_point=(733, 273),
                        reset_confirm_point=(426, 344))

PANEL_CROP_CONFIG = VisionConfig(
    reference_width=907,
    reference_height=509,
    first_cell_center_x=70.0,
    first_cell_center_y=82.0,
    cell_pitch_x=61.7,
    cell_pitch_y=61.5,
    hint_box=(625, 75, 755, 190),
    reset_button_point=(683, 213),
    reset_confirm_point=(376, 284),
)


class GameVision:
    def __init__(self, config: VisionConfig | None = None, asset_dir: Path = ASSET_DIR) -> None:
        self._base_config = config or VisionConfig()
        self._active_config = self._base_config
        self.asset_dir = Path(asset_dir)
        self._cv2 = None
        self._np = None
        self.templates = None
        self._hint_profiles = None
        self._hint_templates = None
        self._focus_overlay_template = None
        self.last_board_read = None
        self.round_board: Board | None = None
        self._load_dependencies_and_templates()

    @property
    def config(self) -> VisionConfig:
        return self._active_config

    def _activate_layout(self, frame) -> None:
        height, width = frame.shape[:2]
        self._active_config = self._base_config
        if self._base_config == VisionConfig():
            if (width, height) == (907, 509):
                self._active_config = PANEL_CROP_CONFIG
            elif (width, height) == (1000, 600):
                self._active_config = CLIENT_CONFIG
            elif (width, height) != (1000, 628):
                raise VisionError(f"窗口尺寸 {width}×{height} 不符合固定游戏布局，等待恢复。")
        self._frame_shape = (height, width)

    def _load_dependencies_and_templates(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("install the image dependencies with: python -m pip install -r requirements.txt") from exc
        self._cv2, self._np = cv2, np
        templates = {}
        for target in TargetType:
            path = self.asset_dir / f"{target.asset_key}.png"
            image = self._read_image(path)
            if image is None:
                raise RuntimeError(f"missing or unreadable target template: {path}")
            templates[target] = image
        self.templates = templates
        self._ice_rim = self._read_image(self.asset_dir / "ui" / "ice_rim.png")
        if self._ice_rim is None:
            raise RuntimeError("missing ice rim template")
        self._focus_overlay_template = self._read_image(
            self.asset_dir / "ui" / "inactive_focus_prompt.png"
        )
        if self._focus_overlay_template is None:
            raise RuntimeError("missing or unreadable inactive-window prompt template")
        self._hint_profiles = {target: [self._color_profile(image)] for target, image in templates.items()}
        self._hint_templates = {target: [] for target in TargetType}

        # The user-provided example shows the pink rabbit ears at larger size.
        # Use it as an additional color profile when it is present.
        rabbit_hint_path = self.asset_dir / "hint_pink_rabbit_ears.png"
        clue_image = self._read_image(rabbit_hint_path)
        if clue_image is not None:
            self._hint_profiles[TargetType.PINK_RABBIT_EARS].append(self._color_profile(clue_image))

        sample_dir = self.asset_dir / "hints"
        if sample_dir.exists():
            for target in TargetType:
                for path in sorted(sample_dir.glob(f"{target.asset_key}_*.png")):
                    image = self._read_image(path)
                    if image is not None:
                        normalized = self._normalize_hint_crop(image)
                        self._hint_templates[target].append(normalized)
                        self._hint_profiles[target].append(self._hint_profile(normalized))

    def _read_image(self, path: Path):
        """OpenCV imread can fail on non-ASCII Windows paths; decode bytes instead."""

        encoded = self._np.fromfile(str(path), dtype=self._np.uint8)
        if encoded.size == 0:
            return None
        return self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)

    def read_board(self, frame) -> BoardRead:
        cv2, np = self._cv2, self._np
        self._activate_layout(frame)
        self._assert_no_focus_overlay(frame)
        height, width = frame.shape[:2]
        sx = width / self.config.reference_width
        sy = height / self.config.reference_height
        self._frame_shape = (height, width)
        rows: list[list[TargetType]] = []
        rescued_mask = 0
        confidences: list[float] = []
        ice_densities: list[float] = []
        for row in range(BOARD_SIZE):
            line: list[TargetType] = []
            for col in range(BOARD_SIZE):
                search_crop = self._cell_search_crop(frame, row, col, sx, sy)
                target, score, _ = self._classify_cell(search_crop, sx, sy)
                index = row * BOARD_SIZE + col
                if score < self.config.cell_min_score:
                    raise VisionError(
                        f"格子 ({row+1},{col+1}) 可能被遮挡（匹配分 {score:.3f}），等待画面恢复。"
                    )
                confidences.append(score)
                ice_density = self._ice_edge_density(self._cell_crop(frame, row, col, sx, sy))
                ice_densities.append(ice_density)
                frozen = self._is_frozen(search_crop, ice_density)
                if self.round_board is not None and frozen and target != self.round_board.cells[index]:
                    raise VisionError(f"待救格 ({row+1},{col+1}) 与本局布局不符，等待复核。")
                line.append(target)
                if not frozen:
                    rescued_mask |= 1 << index
            rows.append(line)
        # Removal of ice changes the sprite, never its underlying type.
        board = self.round_board or Board.from_rows(rows)
        self.last_board_read = BoardRead(board, rescued_mask, tuple(confidences), tuple(ice_densities))
        return self.last_board_read

    def read_hint(self, frame) -> HintRead:
        self._activate_layout(frame)
        self._assert_no_focus_overlay(frame)
        cv2 = self._cv2
        height, width = frame.shape[:2]
        self._frame_shape = (height, width)
        sx = width / self.config.reference_width
        sy = height / self.config.reference_height
        left, top, right, bottom = self.config.hint_box
        x1, y1 = int(left * sx), int(top * sy)
        x2, y2 = int(right * sx), int(bottom * sy)
        crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 40:
            raise VisionError("hint portrait ROI falls outside the captured window")
        crop = self._normalize_hint_crop(crop)
        profile = self._hint_profile(crop)
        scored = []
        for target, references in self._hint_profiles.items():
            histogram_score = max(self._profile_similarity(profile, reference) for reference in references)
            samples = self._hint_templates[target]
            if samples:
                # The two blue characters share a palette. A color match alone
                # must never override their distinct hats and faces.
                direct_score = max(self._direct_hint_score(crop, sample) for sample in samples)
                score = 0.80 * max(0.0, direct_score) + 0.20 * histogram_score
            else:
                score = histogram_score
            scored.append((target, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        best_target, best_score = scored[0]
        runner_up = scored[1][1] if len(scored) > 1 else -1.0
        margin = best_score - runner_up
        confident = best_score >= self.config.hint_min_score and margin >= self.config.hint_min_margin
        return HintRead(best_target, best_score, margin, tuple(scored), confident)

    def changed_cells(self, before, after, state: GameState, clue: TargetType, move) -> tuple[int, ...]:
        """Return predicted cells that now look cleared, not merely different."""

        if before.shape != after.shape:
            raise VisionError("确认去冰时画面尺寸发生变化。")
        self._activate_layout(after)
        self._assert_no_focus_overlay(after)
        affected = move_effect(state.board, move.index, clue) & ~state.rescued_mask
        height, width = after.shape[:2]
        sx, sy = width / self.config.reference_width, height / self.config.reference_height
        changed: list[int] = []
        while affected:
            bit = affected & -affected
            index = bit.bit_length() - 1
            affected ^= bit
            row, col = divmod(index, BOARD_SIZE)
            core_crop = self._cell_crop(after, row, col, sx, sy)
            search = self._cell_search_crop(after, row, col, sx, sy)
            if (not self._is_frozen(search, self._ice_edge_density(core_crop))
                    and self._classify_cell(search, sx, sy)[1] >= self.config.cell_min_score):
                changed.append(index)
        return tuple(changed)

    def click_point(self, move) -> tuple[int, int]:
        height, width = getattr(self, "_frame_shape", (self.config.reference_height, self.config.reference_width))
        sx = width / self.config.reference_width
        sy = height / self.config.reference_height
        x = round((self.config.first_cell_center_x + move.col * self.config.cell_pitch_x) * sx)
        y = round((self.config.first_cell_center_y + move.row * self.config.cell_pitch_y) * sy)
        return x, y

    def scaled_point(self, point: tuple[int, int]) -> tuple[int, int]:
        height, width = getattr(self, "_frame_shape", (self.config.reference_height, self.config.reference_width))
        return (
            round(point[0] * width / self.config.reference_width),
            round(point[1] * height / self.config.reference_height),
        )

    def _assert_no_focus_overlay(self, frame) -> None:
        """Reject the game's inactive-window shade before reading board state."""

        cv2 = self._cv2
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        template = cv2.cvtColor(self._focus_overlay_template, cv2.COLOR_BGR2GRAY)
        left, right = int(width * 0.22), int(width * 0.78)
        top, bottom = int(height * 0.30), int(height * 0.78)
        search = gray[top:bottom, left:right]

        # The supplied reference window's client area is 986x582 pixels; scale
        # each axis independently because the game can be shown in a cropped
        # 907x509 panel. Small extra scales tolerate DPI rounding.
        base_width = template.shape[1] * width / 986.0
        base_height = template.shape[0] * height / 582.0
        best_score = -1.0
        for factor in (0.92, 1.0, 1.08):
            target_width = max(8, round(base_width * factor))
            target_height = max(8, round(base_height * factor))
            if target_width > search.shape[1] or target_height > search.shape[0]:
                continue
            resized = cv2.resize(
                template,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC,
            )
            result = cv2.matchTemplate(search, resized, cv2.TM_CCOEFF_NORMED)
            best_score = max(best_score, float(result.max()))
        if best_score >= 0.72:
            raise VisionError(
                "检测到失焦遮罩‘点击游戏画面继续操作’；窗口已尝试激活，"
                "但遮罩仍在，未读取棋盘或发送格子点击。请手动点游戏画面后重试。"
            )

    def _cell_crop(self, frame, row: int, col: int, sx: float, sy: float):
        return self._crop_at_cell_center(
            frame,
            row,
            col,
            sx,
            sy,
            self.config.cell_crop_width,
            self.config.cell_crop_height,
        )

    def _cell_search_crop(self, frame, row: int, col: int, sx: float, sy: float):
        return self._crop_at_cell_center(
            frame,
            row,
            col,
            sx,
            sy,
            self.config.cell_search_width,
            self.config.cell_search_height,
        )

    def _crop_at_cell_center(self, frame, row, col, sx, sy, base_width, base_height):
        center_x = round((self.config.first_cell_center_x + col * self.config.cell_pitch_x) * sx)
        center_y = round((self.config.first_cell_center_y + row * self.config.cell_pitch_y) * sy)
        crop_w = max(1, round(base_width * sx))
        crop_h = max(1, round(base_height * sy))
        x1 = center_x - crop_w // 2
        y1 = center_y - crop_h // 2
        x2, y2 = x1 + crop_w, y1 + crop_h
        height, width = frame.shape[:2]
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            raise VisionError("7x7 board extends outside the captured window; check window size and calibration")
        return frame[y1:y2, x1:x2]

    def _classify_cell(self, image, sx: float = 1.0, sy: float = 1.0) -> tuple[TargetType, float, float]:
        cv2 = self._cv2
        scored = []
        for target, template in self.templates.items():
            best = -1.0
            for multiplier in (0.9, 1.0, 1.1):
                tw = max(8, round(template.shape[1] * sx * multiplier))
                th = max(8, round(template.shape[0] * sy * multiplier))
                if tw > image.shape[1] or th > image.shape[0]:
                    continue
                resized = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA if multiplier < 1 else cv2.INTER_CUBIC)
                result = cv2.matchTemplate(image, resized, cv2.TM_CCOEFF_NORMED)
                best = max(best, float(result.max()))
            scored.append((target, best))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        best_target, best = scored[0]
        runner_up = scored[1][1]
        margin = best - runner_up
        return best_target, best, margin

    def _edge_density(self, image) -> float:
        gray = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2GRAY)
        edges = self._cv2.Canny(gray, 60, 150)
        return float(self._np.count_nonzero(edges)) / edges.size

    def _is_frozen(self, search, edge_density):
        # Search with a few pixels of tolerance rather than assuming the sprite
        # sits at the exact center. Ears and crowns also have strong edges.
        cv = self._cv2
        band = cv.resize(search, (65, 65))[:26]
        score = float(cv.matchTemplate(band, self._ice_rim, cv.TM_CCOEFF_NORMED).max())
        if score >= 0.60:
            return True
        if score <= 0.40:
            return False
        return edge_density >= self.config.ice_min_top_center_edge_density

    def _ice_edge_density(self, image) -> float:
        """Measure crystal edges in the top-center band of a cell.

        This band avoids the character's ears, crowns, and side accessories.
        On the supplied paired board screenshots, cleared cells score at most
        0.110 here and iced cells start at 0.179.
        """
        gray = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2GRAY)
        edges = self._cv2.Canny(gray, 60, 150) > 0
        height, width = edges.shape
        y_end = max(1, round(height * 10 / 55))
        x_start = max(0, round(width * 8 / 55))
        x_end = min(width, round(width * 47 / 55))
        band = edges[:y_end, x_start:x_end]
        return float(self._np.count_nonzero(band)) / max(1, band.size)

    def _color_profile(self, image):
        cv2, np = self._cv2, self._np
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        # Blue glass and the blue panel background are not useful for identifying
        # the character; keep saturated non-blue pixels and ignore dark outlines.
        non_blue = np.logical_or(hue < 78, hue > 135)
        mask = ((saturation > 48) & (value > 48) & non_blue).astype(np.uint8) * 255
        if int(np.count_nonzero(mask)) < 12:
            mask = ((saturation > 32) & (value > 32)).astype(np.uint8) * 255
        histogram = cv2.calcHist([hsv], [0, 1], mask, [18, 4], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
        return histogram

    def _profile_similarity(self, left, right) -> float:
        distance = float(self._cv2.compareHist(left, right, self._cv2.HISTCMP_BHATTACHARYYA))
        return 1.0 - distance

    def _normalize_hint_crop(self, image):
        cv2 = self._cv2
        # Both the 115px panel and 122px full-window crops use one coordinate space.
        return cv2.resize(image, (130, 122), interpolation=cv2.INTER_AREA)

    def _hint_profile(self, image):
        # Ignore the title, reset button and bottom-left 免费 badge, including
        # its border, on both reference and live portraits. Preserve raw images.
        portrait = image[10:113].copy()
        portrait[78:, :48] = 0
        return self._color_profile(portrait)

    def _direct_hint_score(self, image, template) -> float:
        cv2 = self._cv2
        # Search the hat and upper face with ±4px tolerance. Even the outer
        # search window ends above the badge, so it cannot affect correlation.
        current_gray = cv2.cvtColor(image[10:88], cv2.COLOR_BGR2GRAY)
        template_gray = cv2.cvtColor(template[14:84, 4:126], cv2.COLOR_BGR2GRAY)
        return float(cv2.matchTemplate(current_gray, template_gray, cv2.TM_CCOEFF_NORMED).max())

    def save_hint_sample(self, frame, target: TargetType | int) -> Path:
        """Save a user-labeled clue crop for stronger future recognition."""

        self._activate_layout(frame)
        target = TargetType(target)
        height, width = frame.shape[:2]
        sx, sy = width / self.config.reference_width, height / self.config.reference_height
        left, top, right, bottom = self.config.hint_box
        crop = frame[round(top * sy):round(bottom * sy), round(left * sx):round(right * sx)]
        if crop.size == 0:
            raise VisionError("提示区域不在当前窗口内，无法保存样本")
        normalized = self._normalize_hint_crop(crop)
        sample_dir = self.asset_dir / "hints"
        sample_dir.mkdir(parents=True, exist_ok=True)
        existing = list(sample_dir.glob(f"{target.asset_key}_*.png"))
        numbers = []
        for sample in existing:
            try:
                numbers.append(int(sample.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
        path = sample_dir / f"{target.asset_key}_{max(numbers, default=0) + 1:03d}.png"
        ok, encoded = self._cv2.imencode(".png", normalized)
        if not ok:
            raise VisionError("OpenCV 无法编码提示样本")
        encoded.tofile(str(path))
        return path
