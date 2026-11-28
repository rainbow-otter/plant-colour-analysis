"""Tests for src/normalization.py: color-correction matrix (CCM) fitting and
the quality gate that rejects unreliable fits instead of applying them.
"""
import numpy as np
import pytest

from src.normalization import ColorNormalizer

# Measured colors barely differ from each other, but their reference colors
# are wildly different -- no linear map can satisfy all four, so the fit's
# self-consistency error is necessarily large.
CONTRADICTORY_PATCHES = [
    {'measured_rgb': (100, 100, 100), 'reference_rgb': (10, 10, 10), 'weight': 1.0, 'role': None},
    {'measured_rgb': (101, 100, 100), 'reference_rgb': (250, 250, 250), 'weight': 1.0, 'role': None},
    {'measured_rgb': (100, 101, 100), 'reference_rgb': (10, 250, 10), 'weight': 1.0, 'role': None},
    {'measured_rgb': (100, 100, 101), 'reference_rgb': (250, 10, 250), 'weight': 1.0, 'role': 'white_reference'},
]


@pytest.fixture
def config():
    return {'brightness_boost': 1.0, 'default_weight': 1.0, 'ridge_alpha': 1e-6,
            'max_correction_error': 80.0}


@pytest.fixture
def identity_patches(base_config):
    """Patches built from the real chart layout, with measured == reference
    for every patch -- i.e. a perfectly-read chart. Deliberately sourced from
    the real (non-collinear) config patch RGBs rather than a few hand-picked
    round numbers: an earlier version of this fixture used symmetric values
    like (100,100,100)/(200,50,50)/(50,200,50)/(50,50,200), whose channels
    all summed to 300 -- a hidden linear dependency that made the regression
    matrix singular, and its fit (though still error-free on those 4 points)
    numerically far from identity elsewhere. The real chart's 11 patches
    don't share that degeneracy, so the fit converges to within 1e-5 of a
    true identity matrix (verified empirically while writing this test).
    """
    return [
        {'measured_rgb': tuple(p['rgb']), 'reference_rgb': tuple(p['rgb']),
         'weight': p.get('weight', 1.0), 'role': p.get('role')}
        for p in base_config['color_chart']['patches']
    ]


class TestComputeCcm:
    def test_requires_at_least_four_patches(self, config, identity_patches):
        normalizer = ColorNormalizer(config)
        with pytest.raises(ValueError):
            normalizer.compute_ccm(identity_patches[:3])

    def test_identity_fit_has_near_zero_error(self, config, identity_patches):
        normalizer = ColorNormalizer(config)
        normalizer.compute_ccm(identity_patches)
        quality = normalizer.get_correction_quality(identity_patches)
        assert quality < 1.0

    def test_white_reference_patch_sets_unity_gains_when_already_matching(self, config, identity_patches):
        normalizer = ColorNormalizer(config)
        normalizer.compute_ccm(identity_patches)
        assert normalizer.white_gains == pytest.approx([1.0, 1.0, 1.0], abs=1e-3)

class TestApplyCcm:
    def test_identity_fit_leaves_image_essentially_unchanged(self, config, identity_patches):
        normalizer = ColorNormalizer(config)
        normalizer.compute_ccm(identity_patches)
        img = np.full((4, 4, 3), (80, 120, 160), dtype=np.uint8)  # BGR
        corrected = normalizer.apply_ccm(img)
        assert np.allclose(corrected, img, atol=2)


class TestNormalizeImageQualityGate:
    def test_good_fit_is_applied_and_quality_returned(self, config, identity_patches):
        normalizer = ColorNormalizer(config)
        img = np.full((4, 4, 3), 128, dtype=np.uint8)
        result_img, quality = normalizer.normalize_image(img, identity_patches)
        assert quality is not None
        assert quality < 1.0

    def test_unreliable_fit_is_rejected_and_image_unchanged(self):
        """When the fit's self-consistency error exceeds max_correction_error,
        normalize_image must return the ORIGINAL image untouched and None for
        quality -- applying a wildly unstable matrix to pixels far outside
        the chart can wreck the image's colors, so skipping it is the safe
        default (see normalization.py's max_correction_error docstring).
        """
        strict_config = {'brightness_boost': 1.0, 'default_weight': 1.0,
                          'ridge_alpha': 0.01, 'max_correction_error': 10.0}
        normalizer = ColorNormalizer(strict_config)
        img = np.full((4, 4, 3), 128, dtype=np.uint8)

        result_img, quality = normalizer.normalize_image(img, CONTRADICTORY_PATCHES)

        assert quality is None
        assert np.array_equal(result_img, img)

    def test_none_patches_skips_correction(self, config):
        normalizer = ColorNormalizer(config)
        img = np.full((4, 4, 3), 128, dtype=np.uint8)
        result_img, quality = normalizer.normalize_image(img, None)
        assert quality is None
        assert np.array_equal(result_img, img)


class TestBrightnessLift:
    """brightness_boost: white point -> 255, then shadow-lifting gamma, after the CCM."""

    def _normalizer(self, boost):
        n = ColorNormalizer({'brightness_boost': boost, 'default_weight': 1.0,
                             'ridge_alpha': 1e-6, 'max_correction_error': 80.0})
        n.correction_matrix = np.vstack([np.eye(3), np.zeros((1, 3))]).astype(np.float32)
        n.white_point = 230.0
        return n

    def _apply(self, normalizer, rgb):
        img = np.full((4, 4, 3), rgb[::-1], dtype=np.uint8)  # BGR
        return normalizer.apply_ccm(img)[0, 0][::-1].astype(int)

    def test_boost_one_is_a_no_op(self):
        assert list(self._apply(self._normalizer(1.0), (40, 120, 200))) == [40, 120, 200]

    def test_white_reference_level_goes_to_255(self):
        assert list(self._apply(self._normalizer(1.4), (230, 230, 230))) == [255, 255, 255]

    def test_shadows_are_lifted_more_than_highlights_and_nothing_clips_early(self):
        n = self._normalizer(1.5)
        dark, mid, light = (self._apply(n, (v, v, v))[0] for v in (30, 120, 200))
        assert dark > 30 and mid > 120
        assert (dark - 30) > (light - 200)            # lift shrinks toward white
        assert dark < mid < light < 255                # still monotonic, 200 not clipped

    def test_black_stays_black(self):
        assert list(self._apply(self._normalizer(1.5), (0, 0, 0))) == [0, 0, 0]

    def test_white_point_comes_from_white_reference_patch(self, config, identity_patches):
        n = ColorNormalizer(config)
        n.compute_ccm(identity_patches)
        white = next(p for p in identity_patches if p['role'] == 'white_reference')
        assert n.white_point == max(white['reference_rgb'])
