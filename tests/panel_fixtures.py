"""Offline game frames. Only the panel position changes across host windows."""
from pathlib import Path

import cv2
import numpy as np

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return cv2.imdecode(np.fromfile(str(FIXTURES / name), dtype=np.uint8), cv2.IMREAD_COLOR)


def panel_frame():
    # Leave the fields under test empty but retain the game's static labels.
    reference = fixture("reset_dialog.png")
    frame = np.zeros_like(reference)
    frame[97:128, 70:260] = reference[97:128, 70:260]
    frame[142:177, 665:791] = reference[142:177, 665:791]
    frame[460:497, 660:815] = reference[460:497, 660:815]
    return frame


def embed(panel, width, height, left, top):
    frame = np.full((height, width, 3), (43, 36, 32), dtype=np.uint8)
    frame[top:top+panel.shape[0], left:left+panel.shape[1]] = panel
    return frame
