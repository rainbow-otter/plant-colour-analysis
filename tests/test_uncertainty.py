"""Tests for src/uncertainty.py: plant area uncertainty budget."""
import math
import pytest
from src.uncertainty import compute_area_uncertainty

CFG = {'camera_distance_cm': 50.0, 'camera_distance_half_width_cm': 0.0,
       'object_height_cm': 5.0, 'object_height_half_width_cm': 2.0}


def test_no_scale_returns_empty():
    assert compute_area_uncertainty(1000, None, 5.8, CFG) == {}


def test_height_correction_and_budget():
    r = compute_area_uncertainty(55000, 0.0122, 10.0, CFG)
    assert r['plant_area_cm2_corrected'] == pytest.approx(55000 * 0.0122 ** 2 * 0.81)
    assert r['u_height_pct'] == pytest.approx(2 * 2 / 45 / math.sqrt(3) * 100)
    total = math.sqrt(r['u_scale_pct'] ** 2 + r['u_segmentation_pct'] ** 2 + r['u_height_pct'] ** 2)
    assert r['plant_area_U_rel_pct'] == pytest.approx(2 * total)
    assert r['plant_area_U_cm2'] == pytest.approx(2 * r['plant_area_u_cm2'])
    assert r['height_correction_applied'] is True


def test_height_not_configured_skips_correction():
    r = compute_area_uncertainty(55000, 0.0122, 10.0, {})
    assert r['height_correction_applied'] is False
    assert r['u_height_pct'] == 0.0
    assert r['plant_area_cm2_corrected'] == pytest.approx(55000 * 0.0122 ** 2)
