"""
Uncertainty of the measured plant (projected) area, in cm².

Model: A = N * s^2, where N is the mask size in pixels and s = L_cm / L_px
is the scale derived from the reference chart. Components (independent,
combined per GUM as relative standard uncertainties):

1. scale: chart edge detection (`chart_edge_px`) and the physical tolerance
   of the chart (`chart_tolerance_cm`, rectangular distribution). The scale
   enters squared, so its relative uncertainty is doubled.
2. segmentation: `segmentation_rel_u`, a fixed relative standard uncertainty
   estimated by comparing the program's masks against an independent
   reference segmentation.
3. height: the chart lies on the table while the leaves are `object_height_cm`
   closer to the camera (distance `camera_distance_cm`), so the leaves are
   magnified by D / (D - h) and the area is overestimated by (D / (D - h))^2.
   The area is corrected by ((D - h) / D)^2; the uncertainty of h and D (half
   widths of rectangular distributions) is propagated. Skipped when D or h
   is not configured.

The expanded uncertainty is U = k * u_c (k = 2 by default, ~95%).
"""
import math
from typing import Optional

SQRT3 = math.sqrt(3.0)

DEFAULTS = {
    'chart_edge_px': 1.0,
    'chart_tolerance_cm': 0.05,
    'segmentation_rel_u': 0.037,
    'camera_distance_cm': None,
    'camera_distance_half_width_cm': 0.0,
    'object_height_cm': None,
    'object_height_half_width_cm': 0.0,
    'coverage_factor': 2.0,
}


def compute_area_uncertainty(area_px: float, cm_per_pixel: Optional[float],
                             chart_size_cm: float, config: Optional[dict] = None) -> dict:
    """Return corrected area and its uncertainty components for one plant.

    All `*_rel` values are relative standard uncertainties (fractions, not %).
    Returns an empty dict when the scale is unknown (no cm² value possible).
    """
    if not cm_per_pixel or cm_per_pixel <= 0 or area_px <= 0:
        return {}

    cfg = {**DEFAULTS, **(config or {})}

    # --- scale (doubled: the scale enters the area squared) ---
    chart_px = chart_size_cm / cm_per_pixel
    rel_edge = cfg['chart_edge_px'] / chart_px
    rel_tol = (cfg['chart_tolerance_cm'] / SQRT3) / chart_size_cm
    u_scale_rel = 2.0 * math.hypot(rel_edge, rel_tol)

    # --- segmentation ---
    u_seg_rel = float(cfg['segmentation_rel_u'])

    # --- height of the plant above the chart plane ---
    area_cm2 = area_px * cm_per_pixel ** 2
    distance, height = cfg['camera_distance_cm'], cfg['object_height_cm']
    height_applied = bool(distance) and height is not None and distance > height
    if height_applied:
        correction = ((distance - height) / distance) ** 2
        d_height = (2.0 * cfg['object_height_half_width_cm'] / (distance - height)) / SQRT3
        d_distance = (2.0 * height * cfg['camera_distance_half_width_cm']
                      / (distance * (distance - height))) / SQRT3
        u_height_rel = math.hypot(d_height, d_distance)
    else:
        correction, u_height_rel = 1.0, 0.0

    corrected = area_cm2 * correction
    u_rel = math.sqrt(u_scale_rel ** 2 + u_seg_rel ** 2 + u_height_rel ** 2)
    u_abs = corrected * u_rel

    return {
        'plant_area_cm2_corrected': corrected,
        'plant_area_u_cm2': u_abs,
        'plant_area_U_cm2': cfg['coverage_factor'] * u_abs,
        'plant_area_U_rel_pct': cfg['coverage_factor'] * u_rel * 100.0,
        'u_scale_pct': u_scale_rel * 100.0,
        'u_segmentation_pct': u_seg_rel * 100.0,
        'u_height_pct': u_height_rel * 100.0,
        'height_correction_applied': height_applied,
    }
