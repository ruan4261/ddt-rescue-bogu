"""Digit and visual guards for the rescue count and paid reset dialog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .vision import PanelLocator, VisionError


ASSET_DIR = Path(__file__).with_name("assets") / "ui"
# The number is centered. Cover the entire counter up to (but excluding) the
# adjacent "+" button so the last stroke of a wider number stays connected.
COUNT_ROI = (760, 326, 816, 348)
FREE_RESET_ROI = (665, 256, 704, 280)
RESET_TEXT_ROI = (394, 286, 612, 322)
RESET_COST_ROI = (462, 296, 494, 315)
POINT_CHECK_ROI = (421, 323, 444, 348)
BOUND_POINT_CHECK_ROI = (521, 323, 545, 348)
CONFIRM_BUTTON_ROI = (383, 351, 468, 392)
BUTTONS = {
    "multiplier_1": (875, 430, 930, 456),
    "multiplier_10": (875, 430, 930, 456),
    "claim": (821, 370, 917, 400),
    "ten_blue": (647, 420, 792, 462),
    "ten_cost": (404, 265, 453, 282),
    "ten_terms": (326, 262, 530, 316),
    "ten_ok": (284, 408, 395, 453),
    "insufficient": (413, 302, 587, 331),
}


class SecondaryPasswordRequired(RuntimeError):
    """A confirmed lock dialog always ends the task, without retrying input."""


@dataclass(frozen=True)
class ResetDialogRead:
    text_template_score: float
    point_unchecked_score: float
    bound_checked_score: float
    confirm_button_score: float
    cost_score: float


class ScreenControls:
    """Read small text areas and validate reset controls before clicking."""

    def __init__(self, locator: PanelLocator | None = None) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("缺少图像识别依赖；请运行 python -m pip install -r requirements.txt") from exc
        self.locator = locator or PanelLocator()
        self._cv2 = cv2
        self._np = np
        self._templates = {}
        for name in (*BUTTONS, "point_unchecked", "bound_checked", "confirm_button", "reset_text", "count_zero_glyph"):
            path = ASSET_DIR / f"{name}.png"
            encoded = np.fromfile(str(path), dtype=np.uint8)
            image_mode = cv2.IMREAD_GRAYSCALE if name == "count_zero_glyph" else cv2.IMREAD_COLOR
            image = cv2.imdecode(encoded, image_mode) if encoded.size else None
            if image is None:
                raise RuntimeError(f"缺少弹窗模板：{path}")
            self._templates[name] = image
        self._templates["reset_cost"] = self._templates["reset_text"][10:29, 68:100]
        with np.load(ASSET_DIR / "secondary_lock.npz", allow_pickle=False) as features:
            self._lock_title = features["title"]
            self._lock_message = features["message"]

    def check_lock(self, frame):
        """Match the title and red instruction, never the password entry area."""
        cv = self._cv2
        title = cv.inRange(self._crop(frame, (321, 220, 408, 250)), (145, 180, 195), (255, 255, 255))
        if cv.matchTemplate(title, self._lock_title, cv.TM_CCOEFF_NORMED).max() < 0.72:
            return
        text = cv.inRange(self._crop(frame, (412, 272, 594, 301)), (0, 0, 185), (115, 115, 255))
        if cv.matchTemplate(text, self._lock_message, cv.TM_CCOEFF_NORMED).max() >= 0.72:
            raise SecondaryPasswordRequired("检测到二级密码锁定，脚本已停止。请先在游戏中解除二级密码锁定，再重新启动脚本。")

    def _crop(self, frame, roi: tuple[int, int, int, int]):
        height, width = frame.shape[:2]
        dx, dy = self.locator.locate(frame)
        left, top, right, bottom = roi[0]+dx, roi[1]+dy, roi[2]+dx, roi[3]+dy
        if left < 0 or top < 0 or right > width or bottom > height:
            raise VisionError(f"识别区域 {roi} 超出窗口画面 {width}x{height}")
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            raise VisionError(f"识别区域为空：{roi}")
        return crop

    def matches(self, frame, name, threshold=0.88):
        roi = BUTTONS[name]
        if name in ("claim", "ten_blue"):
            b, g, r = self._cv2.mean(self._crop(frame, roi))[:3]
            if b < 175 or b - r < 35:
                return False
        return self._template_score(frame, roi, name) >= threshold

    def has_free_reset(self, frame) -> bool:
        # The green tag overlaps the lower left of the hint portrait. Restrict
        # detection to this area to exclude the green daily reward stamp.
        cv = self._cv2
        patch = self._crop(frame, FREE_RESET_ROI)
        green = cv.inRange(cv.cvtColor(patch, cv.COLOR_BGR2HSV), (32, 80, 90), (85, 255, 255))
        return cv.countNonZero(green) / green.size >= 0.35

    def ten_dialog(self, frame):
        return (self.matches(frame, "ten_cost", 0.995)
                and self.matches(frame, "ten_terms", 0.94)
                and self.matches(frame, "ten_ok"))

    def read_multiplier(self, frame) -> int | None:
        """Match the real label first. Highlights can open the top of the zero."""
        cv, np = self._cv2, self._np
        roi = BUTTONS["multiplier_10"]
        crop = self._crop(frame, roi)
        if crop[:, :, 2].max() < 165:
            return None  # Inactive window or modal dialog.
        one = self._template_score(frame, roi, "multiplier_1")
        ten = self._template_score(frame, roi, "multiplier_10")
        if max(one, ten) >= 0.82 and abs(one - ten) >= 0.12:
            return 10 if ten > one else 1
        b, g, r = cv.split(cv.resize(crop, (55, 26)))
        mask = ((r > 165) & (g > 130) & (b < 130)).astype(np.uint8)
        edges = np.diff(np.r_[0, mask.any(axis=0), 0].astype(int))
        glyphs = []
        for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            tile = mask[:, left:right]
            rows = np.flatnonzero(tile.any(axis=1))
            glyph = tile[rows[0]:rows[-1]+1]
            if glyph.sum() >= 4:
                glyphs.append(glyph)
        if len(glyphs) not in (2, 3) or any(not 6 <= x.shape[0] <= 16 for x in glyphs):
            return None
        if not 5 <= glyphs[0].shape[1] <= 12 or not 1 <= glyphs[1].shape[1] <= 5:
            return None
        if len(glyphs) == 2:
            return 1
        zero = glyphs[2]
        if not 5 <= zero.shape[1] <= 12:
            return None
        # Fill single-pixel gaps from antialiasing, then check for a counter.
        closed = cv.morphologyEx(np.pad(zero, 2), cv.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        return 10 if cv.connectedComponents(1 - closed, connectivity=4)[0] == 3 else None

    def read_remaining_count(self, frame) -> int:
        crop = self._crop(frame, COUNT_ROI)
        hsv = self._cv2.cvtColor(crop, self._cv2.COLOR_BGR2HSV)
        hue, saturation, value = self._cv2.split(hsv)
        mask = ((hue >= 12) & (hue <= 48) & (saturation > 90) & (value > 100)).astype(self._np.uint8)
        count, _labels, stats, _centers = self._cv2.connectedComponentsWithStats(mask, 8)
        glyphs = [
            (int(x), int(y), int(w), int(h), int(area))
            for x, y, w, h, area in stats[1:count]
            if w >= 2 and h >= 5 and area >= 6
        ]
        if not glyphs:
            raise VisionError("无法识别剩余解救次数数字；安全停止")
        if (any(not (2 <= w <= 8 and 9 <= h <= 11 and 10 <= area <= 50)
                for x, y, w, h, area in glyphs)
                or max(g[1] for g in glyphs) - min(g[1] for g in glyphs) > 1):
            raise VisionError("剩余次数数字可能被遮挡，等待复核。")
        if len(glyphs) != 1:
            return 1  # Nonzero sentinel: multiple separate digit glyphs are not a lone zero.
        x, y, width, height, _area = glyphs[0]
        glyph = mask[y:y + height, x:x + width]
        template = self._templates["count_zero_glyph"]
        cv = self._cv2
        sample = cv.resize(glyph * 255, (template.shape[1], template.shape[0]), interpolation=cv.INTER_NEAREST)
        similarity = float(cv.matchTemplate(sample, template, cv.TM_CCOEFF_NORMED)[0, 0])
        if similarity < 0.60:
            return 1

        # Inspect holes before resizing. Four-connected background keeps diagonal
        # strokes closed. Padding makes the exterior the first white component.
        background = 1 - self._np.pad(glyph, 1)
        holes = cv.connectedComponentsWithStats(background, connectivity=4)[2][2:]
        if similarity >= 0.82 and len(holes) == 1 and holes[0, cv.CC_STAT_HEIGHT] >= height - 3:
            return 0
        # At 6x10, 6 and 9 resemble 0 but enclose only half the digit.
        if similarity < 0.82 and len(holes) in (1, 2) and all(
            2 <= h <= height // 2 and area >= 6 for _, _, _, h, area in holes
        ):
            return 1
        raise VisionError("剩余次数疑似为零，等待复核。")

    def read_reset_dialog(self, frame) -> ResetDialogRead:
        text_score = self._template_score(frame, RESET_TEXT_ROI, "reset_text")
        if text_score < 0.78:
            raise VisionError(f"未确认“消耗3000点券重置区域”弹窗图样（匹配度 {text_score:.3f}）")
        return ResetDialogRead(
            text_template_score=text_score,
            point_unchecked_score=self._template_score(frame, POINT_CHECK_ROI, "point_unchecked"),
            bound_checked_score=self._template_score(frame, BOUND_POINT_CHECK_ROI, "bound_checked"),
            confirm_button_score=self._template_score(frame, CONFIRM_BUTTON_ROI, "confirm_button"),
            cost_score=self._template_score(frame, RESET_COST_ROI, "reset_cost"),
        )

    def _template_score(self, frame, roi, name: str) -> float:
        crop = self._crop(frame, roi)
        template = self._templates[name]
        if crop.shape[:2] != template.shape[:2]:
            crop = self._cv2.resize(crop, (template.shape[1], template.shape[0]), interpolation=self._cv2.INTER_AREA)
        result = self._cv2.matchTemplate(crop, template, self._cv2.TM_CCOEFF_NORMED)
        return float(result[0, 0])

    @staticmethod
    def validate_reset_dialog(read: ResetDialogRead) -> None:
        if read.cost_score < 0.995:
            raise VisionError("无法独立确认重置金额为 3000，未确认扣费。")
        if read.text_template_score < 0.78:
            raise VisionError(f"重置弹窗确认文字匹配度不足（{read.text_template_score:.3f}）；不会确认重置")
        if read.point_unchecked_score < 0.82:
            raise VisionError(
                f"“点券”复选框未确认保持未勾选（匹配度 {read.point_unchecked_score:.3f}）；不会更改复选项或确认"
            )
        if read.bound_checked_score < 0.82:
            raise VisionError(
                f"“绑定点券”未确认处于勾选状态（匹配度 {read.bound_checked_score:.3f}）；不会更改复选项或确认"
            )
        if read.confirm_button_score < 0.72:
            raise VisionError(
                f"未确认“确定”按钮图样（匹配度 {read.confirm_button_score:.3f}）；不会确认重置"
            )
