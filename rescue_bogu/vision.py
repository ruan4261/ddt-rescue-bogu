"""Computer-vision parsing for the fixed 7x7 Rescue Bogu panel.

The game renders target names as pictures, so target recognition uses image
templates and color histograms. Ice detection uses the crystal rim and edges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import weakref

from .model import BOARD_SIZE, Board, GameState, TargetType, move_effect


ASSET_DIR = Path(__file__).with_name("assets")


class VisionError(RuntimeError):
    """Raised when frame geometry or image data cannot be parsed."""


class InputConflict(VisionError):
    """Foreground or pointer changed before sending any input."""


class PanelNotFound(VisionError):
    """The capture may be missing a browser's composited game surface."""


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
    """Base coordinates use the original screenshot. Active ones use the located panel."""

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


class PanelLocator:
    """Find the translation of the reference artwork in a client capture.

    The three templates are static game text from tests/fixtures/reset_dialog.png.
    Correlation handles the dimming behind modal dialogs. All three searches
    use the same offset grid, so no title bar or browser chrome is assumed.
    """

    ANCHORS = (("instructions", 76, 99), ("goal", 675, 144), ("prizes", 664, 461))
    # Visible area needed by the anchors, tile searches and right-hand controls.
    CONTENT = (76, 99, 930, 578)

    def __init__(self, asset_dir=ASSET_DIR):
        import cv2
        import numpy as np
        self.cv = cv2
        self.np = np
        with np.load(Path(asset_dir) / "ui" / "panel_anchors.npz", allow_pickle=False) as data:
            self.templates = [(x, y, data[key]) for key, x, y in self.ANCHORS]
        self._frame = None
        self._offset = None

    def locate(self, frame):
        # Captures are immutable snapshots. Reuse the result only within one
        # snapshot, never infer the next frame's origin from its dimensions.
        if not frame.flags.writeable and self._frame is not None and self._frame() is frame:
            return self._offset
        cv, np = self.cv, self.np
        h, w = frame.shape[:2]
        left, top, right, bottom = self.CONTENT
        nx, ny = w - (right-left) + 1, h - (bottom-top) + 1
        if min(nx, ny) <= 0:
            raise VisionError("游戏内容未完整显示，请展开窗口并露出棋盘和右侧按钮。")
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        hits = {}
        for x, y, template in self.templates:
            th, tw = template.shape
            area = gray[y-top:y-top+ny+th-1, x-left:x-left+nx+tw-1]
            scores = cv.matchTemplate(area, template, cv.TM_CCOEFF_NORMED)
            # Text is pixel-aligned and has sharp correlation peaks.
            ys, xs = np.nonzero(scores >= 0.82)
            if len(xs) > 64:
                raise VisionError("画面中出现大量重复图案，无法唯一定位游戏。")
            for row, col in zip(ys, xs):
                offset = int(col)-left, int(row)-top
                hits[offset] = hits.get(offset, 0) + 1
        matches = [key for key, votes in hits.items() if votes >= 2]
        if not matches:
            raise PanelNotFound("未定位到解救啵咕面板，请确保游戏完整可见、网页缩放为 100%。")
        if len(matches) != 1:
            raise VisionError("窗口中有多个解救啵咕面板，请只保留一个可见面板。")
        self._frame = weakref.ref(frame)
        self._offset = matches[0]
        return self._offset

    def point(self, frame, point):
        dx, dy = self.locate(frame)
        return point[0] + dx, point[1] + dy


class GameVision:
    def __init__(self, config: VisionConfig | None = None, asset_dir: Path = ASSET_DIR) -> None:
        self._base_config = config or VisionConfig()
        # An explicit calibration is for isolated offline image samples.
        self.locator = PanelLocator(asset_dir) if config is None else None
        self.offset = (0, 0)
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
        if self.locator is not None:
            dx, dy = self.offset = self.locator.locate(frame)
            base = self._base_config
            x1, y1, x2, y2 = base.hint_box
            self._active_config = replace(
                base, reference_width=width, reference_height=height,
                first_cell_center_x=base.first_cell_center_x + dx,
                first_cell_center_y=base.first_cell_center_y + dy,
                hint_box=(x1+dx, y1+dy, x2+dx, y2+dy),
                reset_button_point=self.locator.point(frame, base.reset_button_point),
                reset_confirm_point=self.locator.point(frame, base.reset_confirm_point),
            )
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

    def check_frame(self, frame):
        """Refresh the content origin and reject a paused game, including during dialogs."""
        self._activate_layout(frame)
        self._assert_no_focus_overlay(frame)

    def read_board(self, frame) -> BoardRead:
        cv2, np = self._cv2, self._np
        self.check_frame(frame)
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
        self.check_frame(frame)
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

        self.check_frame(after)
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
        dx, dy = self.offset
        # The prompt is a fixed-size in-game sprite, even in a maximized browser.
        search = frame[max(0, dy+240):dy+440, max(0, dx+340):dx+660]
        template = cv2.cvtColor(self._focus_overlay_template, cv2.COLOR_BGR2GRAY)
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            return
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        best_score = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max()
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
        # Older portrait samples have different heights.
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
