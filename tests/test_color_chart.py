"""Tests for src/color_chart.py: chart detection and patch-color extraction."""
import copy

import cv2
import numpy as np
import pytest

from src.color_chart import ColorChartDetector, calculate_color_distance


class TestValidatePatches:
    def test_valid_config_constructs_without_error(self, base_config):
        ColorChartDetector(base_config['color_chart'])

    def test_patch_outside_grid_raises(self, base_config):
        cc_config = copy.deepcopy(base_config['color_chart'])
        cc_config['patches'].append({'row': 99, 'col': 0, 'label': 'bad', 'rgb': [0, 0, 0]})
        with pytest.raises(ValueError, match='outside'):
            ColorChartDetector(cc_config)

    def test_duplicate_label_raises(self, base_config):
        cc_config = copy.deepcopy(base_config['color_chart'])
        dup = dict(cc_config['patches'][0])
        dup['row'], dup['col'] = 3, 2  # an unused grid cell, different label collision
        dup['label'] = cc_config['patches'][1]['label']
        cc_config['patches'].append(dup)
        with pytest.raises(ValueError, match='Duplicate'):
            ColorChartDetector(cc_config)

    def test_multiple_white_references_raises(self, base_config):
        cc_config = copy.deepcopy(base_config['color_chart'])
        extra = {'row': 3, 'col': 2, 'label': 'extra_white', 'rgb': [200, 200, 200],
                 'role': 'white_reference'}
        cc_config['patches'].append(extra)
        with pytest.raises(ValueError, match='white_reference'):
            ColorChartDetector(cc_config)

    def test_get_white_reference_label(self, base_config):
        detector = ColorChartDetector(base_config['color_chart'])
        assert detector.get_white_reference_label() == 'white'


class TestDetectChart:
    def test_finds_embedded_chart(self, base_config, synthetic_photo_with_plant):
        photo, expected_bbox = synthetic_photo_with_plant
        detector = ColorChartDetector(base_config['color_chart'])

        result = detector.detect_chart(photo)

        assert result is not None
        _, bbox = result
        assert bbox == expected_bbox

    def test_no_chart_in_plain_background_returns_none(self, base_config):
        detector = ColorChartDetector(base_config['color_chart'])
        photo = np.full((400, 400, 3), (90, 110, 70), dtype=np.uint8)
        assert detector.detect_chart(photo) is None


class TestExtractColorPatches:
    def test_measured_colors_match_reference_within_tolerance(self, base_config, synthetic_photo_with_plant):
        photo, _ = synthetic_photo_with_plant
        detector = ColorChartDetector(base_config['color_chart'])

        chart_roi, _ = detector.detect_chart(photo)
        patches = detector.extract_color_patches(chart_roi)

        assert len(patches) == len(base_config['color_chart']['patches'])
        for patch in patches:
            dist = calculate_color_distance(patch['measured_rgb'], patch['reference_rgb'])
            assert dist < 5.0, f"{patch['label']}: measured {patch['measured_rgb']} vs reference {patch['reference_rgb']}"


# ---------------------------------------------------------------------------
# Real-world lighting regressions (found on real photos, e.g. IMG_0648/0580):
# shadowed/bluish paper, rotated chart, overexposure.
# ---------------------------------------------------------------------------

def _chart_crop(synthetic_chart_only_photo):
    photo, (x, y, w, h) = synthetic_chart_only_photo
    return photo[y:y + h, x:x + w].copy()


def _place_on_dark_background(chart, angle=0.0, size=(700, 800)):
    """Paste the chart (with a thin gray frame) onto a black 'towel'."""
    canvas = np.full((size[0], size[1], 3), 15, dtype=np.uint8)
    framed = cv2.copyMakeBorder(chart, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(120, 120, 120))
    fh, fw = framed.shape[:2]
    cx, cy = 300, 250
    canvas[cy:cy + fh, cx:cx + fw] = framed
    if angle:
        rot = cv2.getRotationMatrix2D((cx + fw / 2, cy + fh / 2), angle, 1.0)
        canvas = cv2.warpAffine(canvas, rot, (size[1], size[0]), borderValue=(15, 15, 15))
    return canvas


def _apply_shadow(chart, strength=0.55):
    """Darken and blue-tint the lower-right half with a smooth gradient."""
    h, w = chart.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.clip(((xx / w) + (yy / h) - 0.7) / 0.6, 0, 1)[..., None]
    out = chart.astype(np.float32)
    out = out * (1 - strength * t) + np.array([40, 15, 0], np.float32) * t  # BGR: blue tint
    return np.clip(out, 0, 255).astype(np.uint8)


class TestDetectChartLighting:
    def test_shadowed_chart_on_dark_background(self, base_config, synthetic_chart_only_photo):
        chart = _apply_shadow(_chart_crop(synthetic_chart_only_photo))
        photo = _place_on_dark_background(chart)
        result = ColorChartDetector(base_config['color_chart']).detect_chart(photo)

        assert result is not None
        _, (x, y, w, h) = result
        # whole card found, not just its lit half (card incl. frame: 266x216 at (300, 250))
        assert w > 240 and h > 190

    def test_rotated_chart(self, base_config, synthetic_chart_only_photo):
        photo = _place_on_dark_background(_chart_crop(synthetic_chart_only_photo), angle=15)
        assert ColorChartDetector(base_config['color_chart']).detect_chart(photo) is not None

    def test_blank_white_sheet_is_not_a_chart(self, base_config):
        photo = np.full((500, 500, 3), 15, dtype=np.uint8)
        photo[100:400, 100:400] = 240
        assert ColorChartDetector(base_config['color_chart']).detect_chart(photo) is None


class TestPatchBlobsLighting:
    def _blobs_matched(self, detector, roi):
        h, w = roi.shape[:2]
        pw, ph = w // detector.grid_cols, h // detector.grid_rows
        blobs, used, matched = detector._find_content_blobs(roi), set(), 0
        for p in detector.patches:
            if p['role'] if 'role' in p else False:
                continue  # white reference has no blob by design
            blob = detector._match_nearest_blob(
                blobs, used, (p['col'] + .5) * pw, (p['row'] + .5) * ph, .65 * min(pw, ph))
            if blob is not None:
                used.add(id(blob))
                matched += 1
        return matched

    def _expected(self, detector):
        return sum(1 for p in detector.patches if p.get('role') != 'white_reference')

    def test_shadowed_bluish_paper_does_not_merge_patches(self, base_config, synthetic_chart_only_photo):
        detector = ColorChartDetector(base_config['color_chart'])
        roi = _apply_shadow(_chart_crop(synthetic_chart_only_photo), strength=0.4)
        assert self._blobs_matched(detector, roi) == self._expected(detector)

    def test_overexposed_chart_still_finds_gray_patch(self, base_config, synthetic_chart_only_photo):
        detector = ColorChartDetector(base_config['color_chart'])
        roi = _chart_crop(synthetic_chart_only_photo).astype(np.float32)
        roi = np.clip(roi * 0.45 + 255 * 0.55, 0, 255).astype(np.uint8)  # washed out
        assert self._blobs_matched(detector, roi) == self._expected(detector)
