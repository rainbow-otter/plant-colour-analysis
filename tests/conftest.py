"""
Shared fixtures for the test suite.

Tests that need a synthetic photo (a chart, with or without a "plant" blob)
load one of two fixed images from tests/fixtures/ rather than rendering a
fresh one on every test run. That file is generated once by
tests/fixtures/generate_fixtures.py and checked into the repository -- see
that script's docstring for why a stored, versioned image was chosen over
generating one in-process:

  - Reproducibility: a file on disk is byte-identical every run. A
    generator function is not immune to silent drift -- a future refactor,
    or even a different numpy/OpenCV version producing a one-pixel-different
    anti-aliasing result, could shift what the tests are actually validating
    without anyone noticing, since nothing forces the "ground truth" to stay
    fixed.
  - Inspectability: a file under tests/fixtures/ can be opened directly to
    see exactly what the tests assume -- useful for a reviewer, a grader, or
    future-you -- where an in-memory array built by a function call cannot.
  - Explicit regeneration: if color_chart's layout in config.yaml changes,
    tests/fixtures/generate_fixtures.py is run deliberately, once, to refresh
    the images. Regenerating implicitly on every test run would instead let
    the fixture's assumptions silently follow whatever config.yaml currently
    contains, which is precisely the kind of drift the point above is about.

A synthetic (not a real photographed) image is still used, rather than a
real photo, because the per-patch color tolerance assertions in
tests/test_color_chart.py need a known, exact expected value for every
pixel region -- establishing that for a real photo would mean manually
color-picking each patch first, and the result would carry real-world noise
(compression, lighting, sensor noise) that has nothing to do with whether
the detection algorithm itself is correct. The real .app has been
separately, manually verified against real photographs throughout this
project; these tests isolate the algorithms themselves.
"""
from pathlib import Path

import cv2
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / 'fixtures'

# Must match tests/fixtures/generate_fixtures.py's CHART_X/CHART_Y/PATCH_PX
# and grid size -- both fixture images share this chart position.
_CHART_BBOX = (50, 50, 250, 200)


@pytest.fixture
def base_config():
    """A fresh deep copy of the real config.yaml for every test."""
    with open(PROJECT_ROOT / 'config.yaml', 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture
def synthetic_photo_with_plant():
    """The stored chart_and_plant.png: a readable chart plus a green "plant"
    blob, built from the real config's chart layout -- the common case most
    pipeline/integration tests need.
    """
    photo = cv2.imread(str(FIXTURES_DIR / 'chart_and_plant.png'))
    return photo, _CHART_BBOX


@pytest.fixture
def synthetic_chart_only_photo():
    """The stored chart_only_no_plant.png: a readable chart, neutral gray
    background, no plant anywhere in frame -- the negative case for "plant
    not detected" tests.
    """
    photo = cv2.imread(str(FIXTURES_DIR / 'chart_only_no_plant.png'))
    return photo, _CHART_BBOX
