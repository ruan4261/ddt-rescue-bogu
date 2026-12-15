import shutil
import tempfile
import unittest
from pathlib import Path

from rescue_bogu.model import TargetType
from rescue_bogu.target_images import load_target_images, target_labels


class TargetImageCatalogTests(unittest.TestCase):
    def test_root_images_map_by_content_and_use_the_renamed_stem(self):
        images = load_target_images()
        self.assertEqual(set(images), set(TargetType))
        labels = target_labels(images)
        self.assertEqual(len(set(labels.values())), 7)
        for target, path in images.items():
            self.assertEqual(labels[int(target)], path.stem)

    def test_renaming_files_does_not_change_internal_target_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            originals = load_target_images()
            for index, target in enumerate(TargetType):
                shutil.copyfile(originals[target], directory / f"目标{index + 1}.png")
            images = load_target_images(directory)
            self.assertEqual(target_labels(images), {int(target): f"目标{int(target) + 1}" for target in TargetType})

    def test_modified_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            originals = load_target_images()
            for index, target in enumerate(TargetType):
                shutil.copyfile(originals[target], directory / f"目标{index + 1}.png")
            (directory / "目标1.png").write_bytes(b"not the original image")
            with self.assertRaises(ValueError):
                load_target_images(directory)


if __name__ == "__main__":
    unittest.main()
