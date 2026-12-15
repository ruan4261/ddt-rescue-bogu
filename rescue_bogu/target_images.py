"""Renameable root-level target image catalog (matched by pixel-file hash)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .model import TargetType


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_IMAGE_DIR = PROJECT_ROOT / "目标图样"
ASSET_DIR = Path(__file__).with_name("assets")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_target_images(directory: Path = TARGET_IMAGE_DIR) -> dict[TargetType, Path]:
    """Find renamed copies by content hash; users only need to rename files."""

    expected = {
        _sha256(ASSET_DIR / f"{target.asset_key}.png"): target
        for target in TargetType
    }
    found: dict[TargetType, Path] = {}
    if not directory.is_dir():
        raise FileNotFoundError(f"图样目录不存在：{directory}")
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.suffix.casefold() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        target = expected.get(_sha256(path))
        if target is None:
            continue
        if target in found:
            raise ValueError(f"{target.asset_key} 对应的图样出现了重复文件")
        found[target] = path
    missing = [target.asset_key for target in TargetType if target not in found]
    if missing:
        raise ValueError(
            "图样目录未找到全部七张原图（只改文件名，不要编辑图片内容）：" + ", ".join(missing)
        )
    return found


def target_labels(images: dict[TargetType, Path]) -> dict[int, str]:
    return {int(target): path.stem for target, path in images.items()}
