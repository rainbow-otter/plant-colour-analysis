"""Tests for src/loader.py: input file discovery, loading and validation."""
import cv2
import numpy as np
import pytest

from src.loader import ImageLoader


def _write_image(path, shape=(600, 600, 3), color=(100, 150, 80)):
    img = np.full(shape, color, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return img


class TestGetImageFiles:
    def test_finds_jpg_and_png(self, tmp_path):
        _write_image(tmp_path / 'a.jpg')
        _write_image(tmp_path / 'b.png')
        (tmp_path / 'c.txt').write_text('not an image')  # must be ignored

        loader = ImageLoader(str(tmp_path))
        files = loader.get_image_files()

        assert sorted(p.name for p in files) == ['a.jpg', 'b.png']

    def test_case_insensitive_extensions_not_double_counted(self, tmp_path):
        """Regression test: on Windows, Path.glob() is case-insensitive, so a
        naive `iterdir + glob per case variant` approach used to match (and
        count) the same file twice. get_image_files() uses iterdir() + a
        single suffix.lower() comparison instead, so each file is visited
        exactly once regardless of OS or the casing of its extension.
        """
        _write_image(tmp_path / 'UPPER.JPG')
        _write_image(tmp_path / 'lower.jpg')

        loader = ImageLoader(str(tmp_path))
        files = loader.get_image_files()

        assert len(files) == 2

    def test_missing_input_folder_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ImageLoader(str(tmp_path / 'does_not_exist'))


class TestLoadImage:
    def test_loads_png_identically_to_jpg(self, tmp_path):
        """PNG support: cv2.imread decodes PNG into the same 3-channel BGR
        array as JPEG (any alpha channel is dropped by the default
        IMREAD_COLOR flag), so no separate conversion path is needed.
        """
        _write_image(tmp_path / 'photo.png')
        loader = ImageLoader(str(tmp_path))

        result = loader.load_image(tmp_path / 'photo.png')

        assert result is not None
        img, stem = result
        assert stem == 'photo'
        assert img.shape == (600, 600, 3)
        assert img.dtype == np.uint8


class TestValidateImage:
    def test_valid_image_passes(self, tmp_path):
        loader = ImageLoader(str(tmp_path))
        img = np.zeros((600, 600, 3), dtype=np.uint8)
        assert loader.validate_image(img) is True
