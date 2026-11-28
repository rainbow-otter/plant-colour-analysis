"""Tests for src/scale.py: pixel-to-cm scale calibration."""
from src.scale import ScaleCalibrator


class TestAutoMode:
    def test_computes_average_of_width_and_height_scale(self):
        calibrator = ScaleCalibrator({'mode': 'auto'})
        # a 100x100 px chart representing a 10cm x 10cm physical chart
        result = calibrator.compute_cm_per_pixel((0, 0, 100, 100), chart_size_cm=10.0)
        assert result == 0.1

    def test_no_chart_detected_returns_none(self):
        calibrator = ScaleCalibrator({'mode': 'auto'})
        assert calibrator.compute_cm_per_pixel(None, chart_size_cm=10.0) is None


class TestManualMode:
    def test_returns_manual_value_regardless_of_bbox(self):
        calibrator = ScaleCalibrator({'mode': 'manual', 'manual_cm_per_pixel': 0.05})
        assert calibrator.compute_cm_per_pixel((0, 0, 100, 100), chart_size_cm=10.0) == 0.05
        assert calibrator.compute_cm_per_pixel(None, chart_size_cm=10.0) == 0.05

    def test_unset_manual_value_returns_none(self):
        calibrator = ScaleCalibrator({'mode': 'manual'})
        assert calibrator.compute_cm_per_pixel((0, 0, 100, 100), chart_size_cm=10.0) is None
