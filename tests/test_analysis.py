"""Tests for src/analysis.py: color statistics on segmented plant regions."""
import numpy as np
import pytest

from src.analysis import ColorAnalyzer


@pytest.fixture
def analyzer():
    return ColorAnalyzer()


@pytest.fixture
def solid_color_image_and_mask():
    """A 10x10 BGR image split into a known-color masked region and an
    unmasked region of a different color, so stats can be checked exactly.
    """
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:5, :] = (50, 100, 150)   # BGR -> masked region, RGB (150, 100, 50)
    img[5:, :] = (0, 0, 0)        # unmasked region, must not affect stats

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5, :] = 255
    return img, mask


class TestMeanColor:
    def test_mean_matches_known_solid_region(self, analyzer, solid_color_image_and_mask):
        img, mask = solid_color_image_and_mask
        mean_r, mean_g, mean_b = analyzer.calculate_mean_color(img, mask)
        assert (mean_r, mean_g, mean_b) == (150.0, 100.0, 50.0)

    def test_empty_mask_returns_zeros(self, analyzer):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        mask = np.zeros((10, 10), dtype=np.uint8)
        assert analyzer.calculate_mean_color(img, mask) == (0.0, 0.0, 0.0)


class TestStdColor:
    def test_std_nonzero_for_varied_region(self, analyzer):
        img = np.zeros((2, 2, 3), dtype=np.uint8)
        img[0, 0] = (0, 0, 0)
        img[0, 1] = (0, 0, 100)
        img[1, 0] = (0, 0, 0)
        img[1, 1] = (0, 0, 100)
        mask = np.full((2, 2), 255, dtype=np.uint8)
        std_r, _, _ = analyzer.calculate_std_color(img, mask)
        assert std_r == pytest.approx(50.0)


class TestColorStatistics:
    def test_contains_expected_keys(self, analyzer, solid_color_image_and_mask):
        img, mask = solid_color_image_and_mask
        stats = analyzer.calculate_color_statistics(img, mask)
        expected_keys = {
            'mean_r', 'mean_g', 'mean_b', 'median_r', 'median_g', 'median_b',
            'std_r', 'std_g', 'std_b', 'area_px', 'mean_l', 'mean_a', 'mean_b_lab',
        }
        assert expected_keys.issubset(stats.keys())


class TestColorDifference:
    def test_known_euclidean_distance(self, analyzer):
        # 3-4-5 triangle generalized: difference of (3, 4, 0) -> distance 5
        diff = analyzer.calculate_color_difference((0, 0, 0), (3, 4, 0))
        assert diff == pytest.approx(5.0)
