"""Tests for src/segmentation.py: plant/background segmentation."""
import cv2
import numpy as np
import pytest

from src.segmentation import PlantSegmenter


@pytest.fixture
def seg_config(base_config):
    return base_config['segmentation']


@pytest.fixture
def segmenter(seg_config):
    return PlantSegmenter(seg_config)


@pytest.fixture
def photo_with_green_blob():
    """A dull, non-plant-colored background with a solid green circular
    blob standing in for a plant.
    """
    photo = np.full((400, 400, 3), (120, 120, 120), dtype=np.uint8)  # neutral gray: no color cast
    cv2.circle(photo, (200, 200), 80, (40, 170, 85), -1)  # BGR for RGB (85,170,40)-ish green
    return photo


class TestSegment:
    def test_finds_the_green_blob(self, segmenter, photo_with_green_blob):
        mask = segmenter.segment(photo_with_green_blob)
        assert np.count_nonzero(mask) > 0

        # the mask's centroid should land near the blob's center
        x, y, w, h = segmenter.get_bounding_box(mask)
        cx, cy = x + w / 2, y + h / 2
        assert abs(cx - 200) < 20
        assert abs(cy - 200) < 20

    def test_plain_background_yields_empty_mask(self, segmenter):
        photo = np.full((400, 400, 3), (120, 120, 120), dtype=np.uint8)
        mask = segmenter.segment(photo)
        assert np.count_nonzero(mask) == 0


class TestSegmentHsv:
    def test_below_min_area_returns_empty(self, seg_config):
        config = dict(seg_config, min_area=10 ** 7)  # impossibly large
        segmenter = PlantSegmenter(config)
        photo = np.full((400, 400, 3), (90, 110, 70), dtype=np.uint8)
        cv2.circle(photo, (200, 200), 80, (40, 170, 85), -1)
        mask = segmenter.segment_hsv(photo)
        assert np.count_nonzero(mask) == 0


class TestBoundingBoxAndExtraction:
    def test_extract_plant_adds_alpha_channel(self, segmenter, photo_with_green_blob):
        mask = segmenter.segment(photo_with_green_blob)
        plant_img, bbox = segmenter.extract_plant(photo_with_green_blob, mask)

        assert plant_img is not None
        assert plant_img.shape[2] == 4  # BGRA
        x, y, w, h = bbox
        assert plant_img.shape[:2] == (h, w)

    def test_extract_plant_on_empty_mask_returns_none(self, segmenter):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        mask = np.zeros((10, 10), dtype=np.uint8)
        plant_img, bbox = segmenter.extract_plant(img, mask)
        assert plant_img is None
        assert bbox == (0, 0, 0, 0)


class TestRoundContainerFilter:
    """Round glass/plastic containers that pick up plant green must not be kept as plant."""

    def _segmenter(self, base_config):
        return PlantSegmenter(base_config['segmentation'])

    def _scene(self):
        """800x1000 mask: a lobed, solid 'rosette' near the center, plus a hollow
        ragged ring (a jar seen as reflections) top-right with a stray fragment inside it."""
        mask = np.zeros((800, 1000), np.uint8)
        cx, cy = 420, 450
        for k in range(10):                                   # rosette: 10 elongated leaves
            a = k * 2 * np.pi / 10
            tip = (int(cx + 230 * np.cos(a)), int(cy + 230 * np.sin(a)))
            cv2.line(mask, (cx, cy), tip, 255, 60)
        rng = np.random.default_rng(0)
        ring = np.zeros_like(mask)
        cv2.circle(ring, (820, 160), 140, 255, 25)            # thick ring...
        ring[rng.random(ring.shape) < 0.35] = 0               # ...ragged and speckled
        mask = cv2.bitwise_or(mask, ring)
        cv2.rectangle(mask, (790, 140), (850, 190), 255, -1)  # fragment inside the jar (a "label")
        return mask

    def test_jar_and_its_fragments_are_dropped_but_plant_is_kept(self, base_config):
        seg = self._segmenter(base_config)
        mask = self._scene()
        color_img = np.zeros((*mask.shape, 3), np.uint8)
        color_img[mask > 0] = (60, 160, 70)

        kept, points = seg._filter_components(mask, color_img)

        assert kept[450, 420] == 255                          # plant center kept
        assert kept[160:170, 690:700].sum() == 0              # jar ring dropped
        assert kept[140:190, 790:850].sum() == 0              # fragment inside the jar dropped

    def test_solid_round_largest_component_is_never_dropped(self, base_config):
        """A perfectly round, solid blob that is the largest component is the plant."""
        seg = self._segmenter(base_config)
        mask = np.zeros((600, 600), np.uint8)
        cv2.circle(mask, (480, 120), 90, 255, -1)             # off-center, but solid
        color_img = np.zeros((600, 600, 3), np.uint8)
        color_img[mask > 0] = (60, 160, 70)

        kept, _ = seg._filter_components(mask, color_img)

        assert kept[120, 480] == 255


class TestDullPurplePlantTissue:
    """Dull purple/pink leaves (chroma ~10, below the strong-color thresholds) must be
    recovered when attached to green plant, without pulling in the background."""

    TOWEL_BGR = (54, 36, 9)            # dark navy towel
    GREEN_BGR = (73, 157, 113)
    DULL_PURPLE_BGR = (96, 80, 90)     # RGB (90, 80, 96): chroma ~10, fails the strong-color test

    def _scene(self, purple_x):
        img = np.full((600, 600, 3), self.TOWEL_BGR, np.uint8)
        cv2.ellipse(img, (300, 300), (150, 60), 0, 0, 360, self.GREEN_BGR, -1)
        cv2.ellipse(img, (purple_x, 300), (50, 40), 0, 0, 360, self.DULL_PURPLE_BGR, -1)
        return img

    def test_dull_purple_is_missed_by_strong_color_filter_alone(self, segmenter):
        """Guards the premise: if this starts passing, the tests below prove nothing."""
        img = self._scene(purple_x=360)
        strong = segmenter._apply_soil_filter(*segmenter._extract_color_signal(img))
        assert strong[300, 380] == 0

    def test_attached_dull_purple_leaf_is_included(self, segmenter):
        mask = segmenter.segment(self._scene(purple_x=360))
        assert mask[300, 300] == 255        # green leaf
        assert mask[300, 380] == 255        # attached dull purple leaf (adjoins the green leaf)

    def test_background_towel_is_not_included(self, segmenter):
        mask = segmenter.segment(self._scene(purple_x=360))
        assert mask[20:60, 20:60].sum() == 0
        assert mask[540:580, 540:580].sum() == 0

    def test_detached_dull_purple_blob_is_not_grown_from_nothing(self, segmenter):
        """Weak color alone never makes plant: a purple patch far from any plant stays out."""
        img = np.full((600, 600, 3), self.TOWEL_BGR, np.uint8)
        cv2.ellipse(img, (300, 200), (150, 60), 0, 0, 360, self.GREEN_BGR, -1)
        cv2.ellipse(img, (300, 500), (60, 30), 0, 0, 360, self.DULL_PURPLE_BGR, -1)
        mask = segmenter.segment(img)
        assert mask[500, 300] == 0


class TestWeakColorIgnoresSoilTexture:
    """Soil next to a plant has plant-like hue but is speckled; smooth dull tissue is not."""

    def _scene(self, speckled):
        rng = np.random.default_rng(3)
        img = np.full((600, 600, 3), (54, 36, 9), np.uint8)            # navy towel
        cv2.ellipse(img, (250, 300), (150, 60), 0, 0, 360, (73, 157, 113), -1)   # green leaf
        patch = np.full((80, 120, 3), (96, 80, 90), np.uint8)          # dull purple-ish, chroma ~10
        if speckled:                                                   # same mean color, but clods
            noise = rng.integers(-40, 41, (80, 120, 1))
            patch = np.clip(patch.astype(int) + noise, 0, 255).astype(np.uint8)
        img[260:340, 400:520] = patch                                  # adjoins the leaf tip region
        cv2.ellipse(img, (400, 300), (30, 30), 0, 0, 360, (73, 157, 113), -1)   # bridge to the plant
        return img

    def test_smooth_dull_patch_is_recovered(self, segmenter):
        mask = segmenter.segment(self._scene(speckled=False))
        assert mask[300, 470] == 255

    def test_speckled_patch_with_same_color_is_not(self, segmenter):
        mask = segmenter.segment(self._scene(speckled=True))
        assert (mask[300:340, 450:520] > 0).mean() < 0.05


class TestConfigurableThresholds:
    """The soil/plant thresholds come from the config and default to the old values."""

    def test_defaults_match_previous_hardcoded_values(self, seg_config):
        cfg = {k: v for k, v in seg_config.items()
               if k not in ('chroma_min', 'saturation_min', 'value_min')}
        s = PlantSegmenter(cfg)
        assert (s.chroma_min, s.saturation_min, s.value_min) == (22, 45, 40)

    def test_thresholds_are_read_from_config(self, seg_config):
        s = PlantSegmenter({**seg_config, 'chroma_min': 30, 'saturation_min': 60, 'value_min': 50})
        assert (s.chroma_min, s.saturation_min, s.value_min) == (30, 60, 50)

    def test_stricter_threshold_never_enlarges_the_mask(self, seg_config):
        import numpy as np
        rng = np.random.default_rng(0)
        signal = rng.integers(0, 255, (60, 60), dtype=np.uint8)
        chroma = rng.integers(0, 80, (60, 60)).astype(np.float32)
        s_ch = rng.integers(0, 255, (60, 60), dtype=np.uint8)
        v_ch = rng.integers(0, 255, (60, 60), dtype=np.uint8)
        loose = PlantSegmenter({**seg_config, 'chroma_min': 10, 'saturation_min': 20})
        strict = PlantSegmenter({**seg_config, 'chroma_min': 40, 'saturation_min': 90})
        m_loose = loose._apply_soil_filter(signal, chroma, s_ch, v_ch)
        m_strict = strict._apply_soil_filter(signal, chroma, s_ch, v_ch)
        assert (m_strict > 0).sum() <= (m_loose > 0).sum()
