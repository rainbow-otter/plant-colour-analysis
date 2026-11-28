"""
Color normalization module.

Fits a color-correction matrix (CCM) from the measured vs. reference colors
of the chart patches, and applies it to normalize a photo's colors. Patch
identity (which measured color corresponds to which reference color, which
one is the white-balance reference, and how much each should be weighted)
comes from the patch dicts produced by `ColorChartDetector.extract_color_patches`,
rather than from matching two separately-ordered lists by position.
"""

import logging
import cv2
import numpy as np
from typing import List, Optional, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class ColorNormalizer:
    """Computes and applies a color-correction matrix (CCM) from chart patches."""

    def __init__(self, config: dict):
        """
        Args:
            config: the `normalization` section of the app configuration.
                Expected keys: `brightness_boost`, `default_weight`,
                `ridge_alpha`, `max_correction_error`.
        """
        self.config = config
        self.brightness_boost = config.get('brightness_boost', 1.0)
        self.default_weight = config.get('default_weight', 1.0)
        self.ridge_alpha = config.get('ridge_alpha', 1.0)
        # Above this self-consistency error (see get_correction_quality), the
        # fit is treated as unreliable and skipped rather than applied
        # anyway. Calibrated against real photos, not just the ideal case:
        # a studio-perfect chart fits in the low single digits, an ordinary
        # real handheld photo with correctly-read patches typically lands
        # somewhere in the 30-70 range (real lighting/texture/camera color
        # science, nothing wrong), and a genuinely broken read (bad chart
        # alignment, or a badly over/under-exposed chart with washed-out or
        # crushed patches) has been observed well over 100.
        self.max_correction_error = config.get('max_correction_error', 80.0)

        self.correction_matrix: Optional[np.ndarray] = None
        self.white_gains = np.ones(3, dtype=np.float32)
        # Brightest channel of the white reference patch's *target* color
        # (e.g. 230 for [220, 225, 230]). After correction the paper reads at
        # about this level, not 255, so the whole image sits "under" white.
        self.white_point = 255.0

    def compute_ccm(self, measured_patches: List[Dict[str, Any]]) -> np.ndarray:
        """Fit a 3x4 color-correction matrix from measured/reference chart patches.

        Args:
            measured_patches: list of patch dicts as returned by
                `ColorChartDetector.extract_color_patches` (each with
                'measured_rgb', 'reference_rgb', 'weight', 'role').

        Returns:
            The fitted 4x3 correction matrix (also stored on self).

        Raises:
            ValueError: if fewer than 4 patches are provided (a 3x4 affine
                fit needs at least 4 points to be well posed).
        """
        if len(measured_patches) < 4:
            raise ValueError(
                f"Need at least 4 chart patches to fit a color correction matrix, "
                f"got {len(measured_patches)}"
            )

        measured = np.array([p['measured_rgb'] for p in measured_patches], dtype=np.float32)
        reference = np.array([p['reference_rgb'] for p in measured_patches], dtype=np.float32)
        weights = np.array(
            [p.get('weight', self.default_weight) for p in measured_patches], dtype=np.float32
        )

        self.white_gains = self._compute_white_balance_gains(measured_patches, measured)
        self.white_point = self._white_reference_level(measured_patches)
        measured = measured * self.white_gains

        self.correction_matrix = self._fit_correction_matrix(measured, reference, weights)
        return self.correction_matrix

    @staticmethod
    def _white_reference_level(measured_patches: List[Dict[str, Any]]) -> float:
        """Brightest channel of the white-reference patch's reference color, or 255
        if the chart defines no white reference."""
        for p in measured_patches:
            if p.get('role') == 'white_reference':
                return float(max(max(p['reference_rgb']), 1))
        return 255.0

    def _apply_brightness_lift(self, corrected: np.ndarray) -> np.ndarray:
        """Brighten a color-corrected image by raising white and lifting shadows.

        Replaces the old plain `pixels * boost`, which multiplied every pixel
        (so highlights clipped at 255 while dark areas stayed dark, i.e.
        *more* contrast) and did nothing for the main problem: after
        correction the white reference sits at its reference value (~220-230),
        and dark photos come out too dark to threshold well.

        Two steps, both on 0-255 values:
          1. White point: scale so the white reference patch maps to 255.
          2. Shadow lift: gamma `x ** (1 / boost)`. 0 and 255 stay fixed, so
             nothing clips, but darker values rise the most, which lowers
             contrast and recovers detail in dark photos.
        `brightness_boost == 1.0` leaves the image untouched; larger values
        lift more (`0.5-1.0` darkens, for the rare overexposed photo).
        """
        x = np.clip(corrected * (255.0 / self.white_point), 0, 255) / 255.0
        return 255.0 * np.power(x, 1.0 / self.brightness_boost)

    def _compute_white_balance_gains(self, measured_patches: List[Dict[str, Any]],
                                      measured: np.ndarray) -> np.ndarray:
        """Compute per-channel multiplicative gains from the white-reference patch.

        Looks for the patch marked `role: white_reference` (any position in
        the list) rather than assuming a fixed index, so this keeps working
        regardless of chart layout.
        """
        white_index = next(
            (i for i, p in enumerate(measured_patches) if p.get('role') == 'white_reference'),
            None
        )

        if white_index is None:
            return np.ones(3, dtype=np.float32)

        white_measured = measured[white_index]
        white_reference = np.array(measured_patches[white_index]['reference_rgb'], dtype=np.float32)

        gains = white_reference / np.where(white_measured < 1.0, 1.0, white_measured)
        logger.info(f"Auto-WB gains: R:{gains[0]:.2f}, G:{gains[1]:.2f}, B:{gains[2]:.2f}")
        return gains

    def _fit_correction_matrix(self, measured: np.ndarray, reference: np.ndarray,
                                weights: np.ndarray) -> np.ndarray:
        """Solve the weighted, ridge-regularized least-squares fit for the 3x4 CCM.

        An extra column of ones is appended to the measured colors so the
        matrix can also correct a constant offset (shadows/black level),
        not just scale each channel.
        """
        n_colors = len(measured)
        measured_aug = np.column_stack([measured, np.ones(n_colors)])

        W = np.diag(np.sqrt(weights))
        X = W @ measured_aug
        Y = W @ reference

        # Ridge regression stabilizes the fit against noisy/collinear patches.
        # The brightness offset term (last row/col) is left unregularized so
        # it can still correct a constant black-level shift freely.
        identity = np.eye(4)
        identity[3, 3] = 0
        reg = self.ridge_alpha * identity

        xtx = X.T @ X
        return np.linalg.inv(xtx + reg) @ X.T @ Y

    def apply_ccm(self, img: np.ndarray) -> np.ndarray:
        """Apply the previously fitted white-balance gains + CCM to an image.

        Args:
            img: image to correct, BGR.

        Returns:
            Color-corrected image, BGR.

        Raises:
            RuntimeError: if called before `compute_ccm`.
        """
        if self.correction_matrix is None:
            raise RuntimeError("apply_ccm called before compute_ccm; no correction matrix fitted yet")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        h, w, _ = img_rgb.shape

        img_rgb *= self.white_gains

        pixels = img_rgb.reshape(-1, 3)
        pixels_aug = np.column_stack([pixels, np.ones(pixels.shape[0])])
        corrected = pixels_aug @ self.correction_matrix

        if self.brightness_boost != 1.0:
            corrected = self._apply_brightness_lift(corrected)

        corrected = np.clip(corrected, 0, 255).astype(np.uint8)
        return cv2.cvtColor(corrected.reshape(h, w, 3), cv2.COLOR_RGB2BGR)

    def normalize_image(self, img: np.ndarray,
                         measured_patches: Optional[List[Dict[str, Any]]] = None
                         ) -> Tuple[np.ndarray, Optional[float]]:
        """Fit and apply color correction in one step, if enough patches are available
        and the fit is actually trustworthy.

        A fit is rejected (correction skipped) rather than applied when its
        self-consistency error exceeds `max_correction_error` — a wildly
        unstable matrix (e.g. from an over/under-exposed chart) doesn't just
        fail to help, it actively wrecks the image's colors (extreme,
        clipped channels) when applied to pixels far outside the chart.

        Args:
            img: image to normalize, BGR.
            measured_patches: patch dicts from `extract_color_patches`, or
                None if no chart was detected.

        Returns:
            (image, quality): `image` is color-corrected only if correction
            was actually applied, otherwise the original unchanged. `quality`
            is the fit's self-consistency error (see `get_correction_quality`)
            if correction was applied, otherwise None — including when it
            was rejected for being too unreliable.
        """
        if measured_patches is not None and len(measured_patches) >= 4:
            try:
                self.compute_ccm(measured_patches)
                quality = self.get_correction_quality(measured_patches)
                if quality is not None and quality > self.max_correction_error:
                    logger.warning(
                        f"Color correction fit is too unreliable to apply "
                        f"(self-consistency error {quality:.1f} > {self.max_correction_error}) "
                        f"— check chart_patch_grid.jpg in debug output to see if the chart was read "
                        f"correctly; if it was, the chart may be over/under-exposed or the lighting "
                        f"very uneven. Using uncorrected image."
                    )
                    return img, None
                return self.apply_ccm(img), quality
            except Exception as e:
                logger.warning(f"Color correction matrix fit failed ({e}); using uncorrected image")
        return img, None

    def get_correction_quality(self, measured_patches: List[Dict[str, Any]]) -> Optional[float]:
        """Measure how well the fitted CCM corrects the chart patches themselves.

        Applies the fitted white-balance gains and correction matrix to the
        *measured* chart colors and compares the result to the reference
        colors. This is a self-consistency check, not a validation against
        new data, but it's a useful at-a-glance quality number: a small
        value means the fit explains the chart well, a large value suggests
        a bad chart detection, unusual lighting, or too few/noisy patches.

        Args:
            measured_patches: same patch dicts passed to compute_ccm.

        Returns:
            Mean Euclidean RGB error (0-255 scale) across patches, or None
            if no correction matrix has been fitted yet.
        """
        if self.correction_matrix is None:
            return None

        measured = np.array([p['measured_rgb'] for p in measured_patches], dtype=np.float32)
        reference = np.array([p['reference_rgb'] for p in measured_patches], dtype=np.float32)

        corrected = measured * self.white_gains
        corrected_aug = np.column_stack([corrected, np.ones(len(corrected))])
        predicted = corrected_aug @ self.correction_matrix

        errors = np.linalg.norm(predicted - reference, axis=1)
        return float(np.mean(errors))
