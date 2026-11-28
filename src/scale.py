"""
Physical scale calibration.

Converts pixel measurements to centimeters using the color chart as a
known-size reference object present in every photo (a physical square of
side `chart_size_cm`, e.g. 10x10 cm).
"""
from typing import Optional, Tuple


class ScaleCalibrator:
    """Computes a cm-per-pixel scale factor from the detected chart, or a fixed manual value."""

    def __init__(self, config: dict):
        """
        Args:
            config: the `scale` section of the app configuration.
                Expected keys: `mode` ('auto' or 'manual') and
                `manual_cm_per_pixel` (used only when mode == 'manual').
        """
        self.mode = config.get('mode', 'auto')
        self.manual_cm_per_pixel = config.get('manual_cm_per_pixel')

    def compute_cm_per_pixel(self, chart_bbox: Optional[Tuple[int, int, int, int]],
                              chart_size_cm: float) -> Optional[float]:
        """Determine the cm-per-pixel scale factor for one image.

        In 'auto' mode, averages the width- and height-based estimates from
        the detected chart bounding box, which is more robust to a slightly
        non-square detection than using either dimension alone.

        Args:
            chart_bbox: detected chart bounding box (x, y, w, h) in pixels,
                or None if no chart was detected in this image.
            chart_size_cm: physical side length of the (square) chart, cm.

        Returns:
            cm-per-pixel scale factor, or None if it can't be determined
            (manual mode with no value configured yet, or auto mode with no
            chart detected in this image).
        """
        if self.mode == 'manual':
            return self.manual_cm_per_pixel

        if chart_bbox is None:
            return None

        _, _, w, h = chart_bbox
        if w <= 0 or h <= 0:
            return None

        scale_from_width = chart_size_cm / w
        scale_from_height = chart_size_cm / h
        return (scale_from_width + scale_from_height) / 2
