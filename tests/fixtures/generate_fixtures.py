"""One-time generator for the synthetic test images under tests/fixtures/.

Run manually (`python tests/fixtures/generate_fixtures.py`) whenever
`config.yaml`'s `color_chart` layout changes — the resulting images are
checked into the repository and loaded as-is by the test suite, not
regenerated on every test run. See the module docstring in
`tests/conftest.py` for why.

Images are saved as PNG (lossless): the chart-detection tests assert
measured patch colors are within a few RGB units of the reference values
baked into config.yaml, and JPEG's lossy compression would introduce exactly
that order of per-pixel error, undermining the tolerance the test is meant
to check.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent

# Fixed layout shared by every fixture image, so the chart's pixel position
# is a known constant rather than something each test has to be told about.
PHOTO_W, PHOTO_H = 800, 600
CHART_X, CHART_Y = 50, 50
PATCH_PX = 50
PLANT_CENTER = (600, 400)
PLANT_RADIUS = 100
PLANT_RGB = (40, 170, 85)


def render_chart_image(patches, grid_rows, grid_cols, patch_px=PATCH_PX, inset=8,
                        bg_bgr=(235, 235, 235)):
    """Render a synthetic chart crop: a grid_rows x grid_cols grid where each
    configured patch is drawn as an inset square of its reference RGB color,
    leaving a light lattice border between patches and around the edge.

    The inset matters: ColorChartDetector.detect_chart looks for one bright,
    high-solidity rectangular region, and patches drawn edge-to-edge (no
    visible border between them) don't form that -- verified empirically
    while first building this fixture: solidity dropped to ~0.64 without the
    inset (below the detector's 0.8 threshold), vs. ~0.99 with it.
    """
    height, width = grid_rows * patch_px, grid_cols * patch_px
    img = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    for patch in patches:
        r, g, b = patch['rgb']
        y1 = patch['row'] * patch_px + inset
        x1 = patch['col'] * patch_px + inset
        y2 = y1 + (patch_px - 2 * inset)
        x2 = x1 + (patch_px - 2 * inset)
        img[y1:y2, x1:x2] = (b, g, r)
    return img


def render_full_photo(color_chart_config, plant_center=None):
    """Render a full synthetic photo: a dull, non-white background with an
    embedded chart and, optionally, a solid-color circular "plant" blob
    elsewhere in the frame.

    Returns:
        (photo, chart_bbox) where chart_bbox is (x, y, w, h) of the embedded
        chart, in photo pixel coordinates.
    """
    patches = color_chart_config['patches']
    grid_rows, grid_cols = color_chart_config['grid_rows'], color_chart_config['grid_cols']
    bg_bgr = (90, 110, 70) if plant_center is not None else (120, 120, 120)

    photo = np.full((PHOTO_H, PHOTO_W, 3), bg_bgr, dtype=np.uint8)
    chart = render_chart_image(patches, grid_rows, grid_cols)
    ch, cw = chart.shape[:2]
    photo[CHART_Y:CHART_Y + ch, CHART_X:CHART_X + cw] = chart

    if plant_center is not None:
        r, g, b = PLANT_RGB
        cv2.circle(photo, plant_center, PLANT_RADIUS, (b, g, r), -1)

    return photo, (CHART_X, CHART_Y, cw, ch)


def main():
    with open(PROJECT_ROOT / 'config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    color_chart_config = config['color_chart']

    plant_photo, plant_bbox = render_full_photo(color_chart_config, plant_center=PLANT_CENTER)
    plant_path = FIXTURES_DIR / 'chart_and_plant.png'
    cv2.imwrite(str(plant_path), plant_photo)
    print(f"wrote {plant_path} (chart bbox {plant_bbox})")

    empty_photo, empty_bbox = render_full_photo(color_chart_config, plant_center=None)
    empty_path = FIXTURES_DIR / 'chart_only_no_plant.png'
    cv2.imwrite(str(empty_path), empty_photo)
    print(f"wrote {empty_path} (chart bbox {empty_bbox})")


if __name__ == '__main__':
    sys.exit(main())
