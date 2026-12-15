"""Digit and visual guards for the rescue count and paid reset dialog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .vision import VisionError


ASSET_DIR = Path(__file__).with_name("assets") / "ui"
COUNT_ROI = (758, 324, 798, 351)
RESET_TEXT_ROI = (394, 286, 612, 322)
POINT_CHECK_ROI = (421, 323, 444, 348)
BOUND_POINT_CHECK_ROI = (521, 323, 545, 348)
CONFIRM_BUTTON_ROI = (383, 351, 468, 392)


@dataclass(frozen=True)
class ResetDialogRead:
    text_template_score: float
    point_unchecked_score: float
    bound_checked_score: float
    confirm_button_score: float


class ScreenControls:
    """Read small text areas and validate reset controls before clicking."""

    def __init__(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("缺少图像识别依赖；请运行 python -m pip install -r requirements.txt") from exc
        self._cv2 = cv2
        self._np = np
        self._templates = {}
        for name in ("point_unchecked", "bound_checked", "confirm_button", "reset_text", "count_zero_glyph"):
            path = ASSET_DIR / f"{name}.png"
            encoded = np.fromfile(str(path), dtype=np.uint8)
            image_mode = cv2.IMREAD_GRAYSCALE if name == "count_zero_glyph" else cv2.IMREAD_COLOR
            image = cv2.imdecode(encoded, image_mode) if encoded.size else None
            if image is None:
                raise RuntimeError(f"缺少弹窗模板：{path}")
            self._templates[name] = image

    @staticmethod
    def _crop(frame, roi: tuple[int, int, int, int]):
        height, width = frame.shape[:2]
        if 800 <= width < 950 and 480 <= height < 570:
            # Older captures contain only the 907x509 game panel, cropped at
            # (50,88) from the full 1000x628 window.
            roi = (roi[0] - 50, roi[1] - 88, roi[2] - 50, roi[3] - 88)
        else:
            sx, sy = width / 1000, height / 628
            roi = (round(roi[0] * sx), round(roi[1] * sy), round(roi[2] * sx), round(roi[3] * sy))
        left, top, right, bottom = roi
        if left < 0 or top < 0 or right > width or bottom > height:
            raise VisionError(f"识别区域 {roi} 超出窗口画面 {width}x{height}")
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            raise VisionError(f"识别区域为空：{roi}")
        return crop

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
        if len(glyphs) != 1:
            return 1  # Nonzero sentinel: multiple separate digit glyphs are not a lone zero.
        x, y, width, height, _area = glyphs[0]
        glyph = mask[y:y + height, x:x + width] * 255
        template = self._templates["count_zero_glyph"]
        if glyph.shape[:2] != template.shape[:2]:
            glyph = self._cv2.resize(glyph, (template.shape[1], template.shape[0]), interpolation=self._cv2.INTER_NEAREST)
        similarity = float(self._cv2.matchTemplate(glyph, template, self._cv2.TM_CCOEFF_NORMED)[0, 0])
        if similarity >= 0.82:
            return 0
        return 1

    def read_reset_dialog(self, frame) -> ResetDialogRead:
        text_score = self._template_score(frame, RESET_TEXT_ROI, "reset_text")
        if text_score < 0.78:
            raise VisionError(f"未确认“消耗3000点券重置区域”弹窗图样（匹配度 {text_score:.3f}）")
        return ResetDialogRead(
            text_template_score=text_score,
            point_unchecked_score=self._template_score(frame, POINT_CHECK_ROI, "point_unchecked"),
            bound_checked_score=self._template_score(frame, BOUND_POINT_CHECK_ROI, "bound_checked"),
            confirm_button_score=self._template_score(frame, CONFIRM_BUTTON_ROI, "confirm_button"),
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
