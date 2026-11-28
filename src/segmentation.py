"""
Plant segmentation module.

Implements the plant/background segmentation used by the pipeline (`segment`,
a combined green/pink/brown color-signal + soil filter + shape analysis) plus
two simpler, unused-by-default alternatives (`segment_hsv`, `segment_grabcut`)
kept for experimentation/comparison.
"""
import math
import numpy as np
import cv2
from typing import Tuple, Optional, List


class PlantSegmenter:
    """Segments plants from background using different methods."""

    def __init__(self, config: dict):
        """Initialize the segmenter from the `segmentation` section of the app config.

        Args:
            config: configuration dictionary with segmentation settings.
                Expected keys: `method`, `hsv_green`, `min_area`,
                `exclude_bottom_percent`, `morphology`. Optional keys:
                `chroma_min`, `saturation_min`, `value_min` (default 22, 45, 40).
        """
        self.config = config
        self.method = config['method']
        self.hsv_green = config['hsv_green']
        self.min_area = config['min_area']
        self.exclude_bottom_percent = config['exclude_bottom_percent']
        self.morphology = config['morphology']
        # Soil/plant decision thresholds (see _apply_soil_filter); the defaults
        # reproduce the previous hard-coded values, so older configs still work.
        self.chroma_min = int(config.get('chroma_min', 22))
        self.saturation_min = int(config.get('saturation_min', 45))
        self.value_min = int(config.get('value_min', 40))

    def segment_hsv(self, img: np.array) -> np.ndarray:
        """Segment the plant using simple HSV color thresholding.

        Args:
            img: input image, BGR.

        Returns:
            Binary mask of the plant (255 = plant, 0 = background).
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        h_min = self.hsv_green['h_min']
        h_max = self.hsv_green['h_max']
        s_min = self.hsv_green['s_min']
        v_min = self.hsv_green['v_min']

        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, 255, 255])

        mask = cv2.inRange(hsv, lower, upper)

        if self.exclude_bottom_percent > 0:
            height = mask.shape[0]
            cutoff = int(height * (1 - self.exclude_bottom_percent / 100))
            mask[cutoff:, :] = 0
        mask = self._apply_morphology(mask)
        mask = self._select_largest_component(mask)
        mask = self._fill_holes(mask)

        return mask

    def segment_grabcut(self, img: np.ndarray) -> np.ndarray:
        """Segment the plant using the GrabCut algorithm.

        Args:
            img: input image, BGR.

        Returns:
            Binary mask of the plant.
        """
        mask = np.zeros(img.shape[:2], np.uint8)

        h, w = img.shape[:2]
        margin = int(min(h, w) * 0.1)
        rect = (margin, margin, w - 2 * margin, h - 2 * margin)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

        mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8') * 255
        mask = self._apply_morphology(mask)

        return mask

    def segment(self, img: np.ndarray) -> np.ndarray:
        """Segment the plant from its background.

        Pipeline: strip stickers/glare, build a combined green/pink/brown
        color signal, filter out low-saturation soil with a chroma+HSV mask,
        keep only plausible plant-shaped connected components, then clip the
        result to their convex hull to close small gaps between leaves.

        Args:
            img: input image, BGR.

        Returns:
            Binary mask of the plant (255 = plant, 0 = background).
        """
        work_img = self._mask_labels_and_trash(img.copy())

        plant_signal, chroma, s_ch, v_ch = self._extract_color_signal(work_img)
        mask = self._apply_soil_filter(plant_signal, chroma, s_ch, v_ch)

        temp_mask, plant_points = self._filter_components(mask, work_img)
        if not plant_points:
            return temp_mask

        # Only now recover dull purple/pink/brown plant tissue, and only next to
        # components already accepted as plant: growing earlier would also
        # enlarge debris/containers and let them slip past the filters above.
        temp_mask, plant_points = self._grow_into_weak_plant_color(temp_mask, work_img)

        hull_mask = self._build_hull_mask(mask.shape, plant_points)
        return self._finalize_mask(temp_mask, hull_mask)

    def _extract_color_signal(self, work_img: np.ndarray):
        """Build the combined green/pink/brown plant-color signal, plus the LAB chroma
        and HSV saturation/value channels the soil filter needs.

        Args:
            work_img: image with stickers/glare already masked out, BGR.

        Returns:
            (plant_signal, chroma, s_ch, v_ch)
        """
        img_blur = cv2.GaussianBlur(work_img, (5, 5), 0)
        lab = cv2.cvtColor(img_blur, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
        s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

        # Color signals: greenness, pinkness (LAB a*), brown/redness
        sig_green = np.clip(img_blur[:, :, 1].astype(np.float32) - img_blur[:, :, 0].astype(np.float32), 0, 255)
        sig_pink = np.clip(a_ch.astype(np.float32) - 127, 0, 255)
        sig_brown = np.clip(img_blur[:, :, 2].astype(np.float32) - img_blur[:, :, 1].astype(np.float32), 0, 255)
        plant_signal = np.clip(sig_green + sig_pink + sig_brown, 0, 255).astype(np.uint8)

        # LAB chroma: how far a pixel's color is from neutral gray (soil is low-chroma)
        chroma = cv2.magnitude(a_ch.astype(np.float32) - 128, b_ch.astype(np.float32) - 128)

        return plant_signal, chroma, s_ch, v_ch

    # Weak plant color, recovered next to accepted plant. Two tiers, because the
    # colors of dull plant tissue overlap those of soil and the pot's plastic
    # (warm gray/brown, hue ~80-110 deg, chroma < 10), so olive/brown hues need
    # much stronger evidence than pink/purple ones, which soil and plastic never have.
    #
    # Hue is CIELAB atan2(b*, a*) in degrees.
    #  * anthocyanin tier: red / pink / violet (and reddish-brown) tissue
    ANTHO_HUE_MIN_DEG = -65.0
    ANTHO_HUE_MAX_DEG = 50.0
    ANTHO_MIN_CHROMA = 6.0
    ANTHO_MAX_REACH = 0.08         # fraction of the shorter image side
    #  * olive tier: dull/shaded green-brown tissue, hue overlaps soil -> strict
    OLIVE_HUE_MAX_DEG = 140.0
    OLIVE_MIN_CHROMA = 10.0
    OLIVE_HUE_TOLERANCE_DEG = 30.0   # around this photo's own accepted-plant median hue (soil is browner)
    # Leaf tissue is smooth, soil is speckled with clods and the pot's plastic edge
    # is a thin line: local std-dev of lightness (window ~1.1% of the short side).
    # Measured: real dull leaves median ~9 (p90 21), soil/pot median 37-50 (p10 >= 20).
    WEAK_MAX_TEXTURE = 16.0
    WEAK_TEXTURE_WINDOW_FRACTION = 0.011
    OLIVE_MAX_REACH = 0.025
    WEAK_MIN_LIGHTNESS = 0.22      # fraction of full scale; excludes dark soil/pot shadow
    WEAK_NEGATIVE_HUE_MIN_A = 3.0  # violet side (b* < 0) must still be reddish (a* > 3), not blue
    # A weak pixel must differ from THIS photo's background by more than the
    # background differs from itself (its own texture/noise), and by at least
    # this much in any case (Lab distance, L on a 0-100 scale).
    WEAK_MIN_BACKGROUND_DELTA = 14.0
    WEAK_BACKGROUND_NOISE_MADS = 4.0   # robust (median + k*MAD): objects in the background don't inflate it

    def _weak_plant_color_mask(self, work_img: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
        """Pixels with plant-like color that the strong-color test missed, near accepted plant.

        The primary mask (`_apply_soil_filter`) needs strong color (Otsu on a
        green/pink/brown signal, chroma > 22 or S > 45), which drops dull
        purple/pink/brown leaves (chroma ~10-17) even though they are
        clearly plant. This looser test is only trusted near, and connected
        to, accepted plant (see `_grow_into_weak_plant_color`), and it is
        calibrated per photo: the background's own color and noise are
        measured from the pixels far from the plant, so a textured or
        warm-toned towel raises the bar automatically instead of leaking.
        """
        height, width = seed_mask.shape
        short_side = min(height, width)
        blurred = cv2.GaussianBlur(work_img, (7, 7), 0)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
        lightness, a, b = lab[:, :, 0] / 255.0, lab[:, :, 1] - 128, lab[:, :, 2] - 128

        chroma = np.hypot(a, b)
        hue = np.degrees(np.arctan2(b, a))
        violet_side_ok = (b >= 0) | (a >= self.WEAK_NEGATIVE_HUE_MIN_A)
        bright_enough = lightness >= self.WEAK_MIN_LIGHTNESS

        anthocyanin = ((hue >= self.ANTHO_HUE_MIN_DEG) & (hue <= self.ANTHO_HUE_MAX_DEG)
                       & violet_side_ok & (chroma >= self.ANTHO_MIN_CHROMA) & bright_enough)
        # Olive/brown hues overlap soil and the pot, so they count only if close to
        # the hue of the plant already accepted in THIS photo.
        plant_hue = float(np.median(hue[seed_mask > 0])) if np.any(seed_mask > 0) else 120.0
        olive = ((hue > self.ANTHO_HUE_MAX_DEG) & (hue <= self.OLIVE_HUE_MAX_DEG)
                 & (np.abs(hue - plant_hue) <= self.OLIVE_HUE_TOLERANCE_DEG)
                 & (chroma >= self.OLIVE_MIN_CHROMA) & bright_enough)

        def reach_zone(fraction: float) -> np.ndarray:
            r = max(3, int(fraction * short_side))
            return cv2.dilate(seed_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0

        wide_zone = reach_zone(max(self.ANTHO_MAX_REACH, self.OLIVE_MAX_REACH))
        plantlike = (anthocyanin & reach_zone(self.ANTHO_MAX_REACH)) | (olive & reach_zone(self.OLIVE_MAX_REACH))

        window = max(5, int(round(self.WEAK_TEXTURE_WINDOW_FRACTION * short_side))) | 1
        gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = cv2.blur(gray, (window, window))
        texture = np.sqrt(np.maximum(cv2.blur(gray * gray, (window, window)) - mean * mean, 0))
        plantlike &= texture <= self.WEAK_MAX_TEXTURE

        # Per-photo background model, from pixels well away from the plant.
        lab_l = lab[:, :, 0] * (100.0 / 255.0)
        not_blacked_out = work_img.max(axis=2) > 0           # chart/labels were painted pure black
        background = (~wide_zone) & not_blacked_out
        if background.sum() > 1000:
            samples = np.stack([lab_l[background], a[background], b[background]], axis=1)[::7]
            bg_center = np.median(samples, axis=0)
            bg_distance = np.linalg.norm(samples - bg_center, axis=1)
            median_distance = np.median(bg_distance)
            mad = np.median(np.abs(bg_distance - median_distance)) * 1.4826
            noise = median_distance + self.WEAK_BACKGROUND_NOISE_MADS * mad
            delta = np.sqrt((lab_l - bg_center[0]) ** 2 + (a - bg_center[1]) ** 2 + (b - bg_center[2]) ** 2)
            plantlike &= delta > max(self.WEAK_MIN_BACKGROUND_DELTA, noise)

        weak = plantlike.astype(np.uint8) * 255
        # open: drop speckle and thin noisy chains; close: bridge the holes that
        # fabric-like leaf texture punches into dull-colored regions.
        weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return cv2.morphologyEx(weak, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    WEAK_SEED_MIN_AREA_FRACTION = 0.2      # of the largest accepted component

    def _substantial_components(self, kept_mask: np.ndarray) -> np.ndarray:
        """Accepted components big enough to be the plant itself (>= 20% of the largest).

        Weak-color growth starts only from these: small accepted fragments
        (bits of a glass container, a label edge) are not worth growing from,
        and growing them would only enlarge debris.
        """
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(kept_mask, connectivity=8)
        if num_labels <= 1:
            return kept_mask.copy()
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.flatnonzero(areas >= self.WEAK_SEED_MIN_AREA_FRACTION * areas[1:].max())
        keep = keep[keep != 0]
        return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)

    def _grow_into_weak_plant_color(self, kept_mask: np.ndarray,
                                     work_img: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Hysteresis: extend the accepted plant mask with weak-colored regions touching it.

        A weak-color component is kept only if it overlaps the accepted plant
        mask, so a dull purple leaf or leaf margin attached to well-colored
        plant is recovered, while weakly-colored debris elsewhere in the frame
        is ignored.

        Args:
            kept_mask: filled components accepted by `_filter_components`.
            work_img: the same working image (BGR).

        Returns:
            (grown_mask, plant_points): the extended mask and the external
            contours of its components (for the convex-hull limiter).
        """
        seeds = self._substantial_components(kept_mask)
        weak = self._weak_plant_color_mask(work_img, seeds)
        combined = cv2.bitwise_or(kept_mask, weak)

        _, labels = cv2.connectedComponents(combined, connectivity=8)
        seeded = np.unique(labels[seeds > 0])
        seeded = seeded[seeded != 0]
        # Never remove anything already accepted (e.g. a small detached leaf): only add.
        grown = cv2.bitwise_or(kept_mask, np.where(np.isin(labels, seeded), 255, 0).astype(np.uint8))

        contours, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return grown, list(contours)

    def _apply_soil_filter(self, plant_signal: np.ndarray, chroma: np.ndarray,
                            s_ch: np.ndarray, v_ch: np.ndarray) -> np.ndarray:
        """Threshold the plant-color signal and reject low-chroma/low-saturation/dark soil pixels.

        Args:
            plant_signal: combined green/pink/brown signal from `_extract_color_signal`.
            chroma: LAB chroma from `_extract_color_signal`.
            s_ch: HSV saturation channel.
            v_ch: HSV value channel.

        Returns:
            Binary mask before connected-component/shape filtering.
        """
        _, mask_chroma = cv2.threshold(chroma.astype(np.uint8), self.chroma_min, 255, cv2.THRESH_BINARY)
        _, mask_s = cv2.threshold(s_ch, self.saturation_min, 255, cv2.THRESH_BINARY)

        mask = cv2.threshold(plant_signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        # A pixel must have color (chroma OR saturation) and not be near-black background
        color_filter = cv2.bitwise_or(mask_chroma, mask_s)
        mask = cv2.bitwise_and(mask, color_filter)
        mask = cv2.bitwise_and(mask, cv2.threshold(v_ch, self.value_min, 255, cv2.THRESH_BINARY)[1])
        return mask

    def _filter_components(self, mask: np.ndarray, color_img: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Keep only connected components large enough / plant-like enough to be plant material.

        Each leaf is filled in individually (rather than through one combined
        contour) so gaps between separate leaves don't get bridged here.

        Two independent rejection checks apply to any component smaller than
        40% of the largest one (the largest is always trusted regardless of
        shape/color): a near-perfect rectangle is treated as debris, and a
        bright-but-desaturated region is treated as glare/reflection (e.g.
        a window) rather than plant material — real plant color (green,
        pink, brown) is reliably more saturated than a washed-out highlight,
        even a warm-toned one that a pure green/blue/red-based signal alone
        wouldn't flag.

        Args:
            mask: binary mask from `_apply_soil_filter`.
            color_img: the same working image `_apply_soil_filter` was
                computed from (BGR), used to check each candidate
                component's actual color.

        Returns:
            (temp_mask, plant_points): `temp_mask` has the kept components
            filled in; `plant_points` is the list of their contours (empty
            if none were kept).
        """
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        plant_points = []
        temp_mask = np.zeros_like(mask)
        hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)

        if num_labels > 1:
            max_area = np.max(stats[1:, cv2.CC_STAT_AREA])
            container_circles = self._find_round_containers(labels, stats, mask.shape, max_area)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < 150:
                    continue

                obj_mask = (labels == i).astype(np.uint8)
                cnts, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue

                # Skip the container itself (found above) and its stray
                # fragments: rim crescents, reflections, specks inside its circle.
                if self._belongs_to_container(i, stats, container_circles, area == max_area):
                    continue

                if area < max_area * 0.4:
                    # Reject small, near-rectangular fragments (dirt clods, debris)
                    rect = cv2.minAreaRect(cnts[0])
                    rect_area = rect[1][0] * rect[1][1]
                    is_rectangular_debris = (area / rect_area if rect_area > 0 else 1) > 0.85

                    # Reject bright, low-saturation regions (glare/reflections,
                    # e.g. a window) — real plant color is more saturated even
                    # when it's not green (pink flowers, brown stems).
                    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                        stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                    roi_hsv = hsv[y:y + h, x:x + w]
                    is_glare = roi_hsv[:, :, 2].mean() > 180 and roi_hsv[:, :, 1].mean() < 65

                    if is_rectangular_debris or is_glare:
                        continue

                plant_points.append(cnts[0])
                cv2.drawContours(temp_mask, [cnts[0]], -1, 255, -1)

        return temp_mask, plant_points

    # Convex-hull roundness above which a component is considered a round
    # container rather than a plant. Measured on a real photo (IMG_0951): glass
    # jar hull circularity 0.987 / fill of enclosing circle 0.906; the
    # plant rosette's hull 0.93 / 0.82. Thresholds sit between the two.
    ROUND_HULL_CIRCULARITY = 0.96
    ROUND_HULL_CIRCLE_FILL = 0.87
    ROUND_LARGEST_MAX_DENSITY = 0.6        # mask area / hull area, required to drop the largest component
    ROUND_MIN_HULL_AREA_FRACTION = 0.015   # of the whole image; ignores small leaf bits

    def _round_container_circle(self, contours: List[np.ndarray], mask_shape: Tuple[int, int],
                                 is_largest: bool) -> Optional[Tuple[float, float, float]]:
        """The (cx, cy, radius) of a component that is a round object (glass jar, dish, cup)
        rather than a plant, or None if it isn't one.

        The test is on the component's convex hull: its circularity
        (4*pi*A/P^2) and how completely it fills its minimum enclosing circle
        must both be near 1. The largest component is normally the plant and
        is exempt, unless it is also off-center (outside the central 50% of
        the frame) and hollow in the mask — then it is a container that
        happens to be bigger than a young plant.
        """
        height, width = mask_shape
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        hull_area = cv2.contourArea(hull)
        hull_perimeter = cv2.arcLength(hull, True)
        if hull_area < self.ROUND_MIN_HULL_AREA_FRACTION * width * height or hull_perimeter <= 0:
            return None

        circularity = 4 * np.pi * hull_area / hull_perimeter ** 2
        (cx, cy), radius = cv2.minEnclosingCircle(hull)
        circle_fill = hull_area / (np.pi * radius * radius)
        if not (circularity >= self.ROUND_HULL_CIRCULARITY and circle_fill >= self.ROUND_HULL_CIRCLE_FILL):
            return None

        if is_largest:
            # The largest component is the plant unless proven otherwise. A
            # container is also hollow/ragged in the color mask (reflections,
            # transparency: density 0.43 on IMG_0951), a solid plant blob is not.
            is_central = abs(cx - width / 2) < width * 0.25 and abs(cy - height / 2) < height * 0.25
            density = cv2.contourArea(max(contours, key=cv2.contourArea)) / hull_area
            if is_central or density >= self.ROUND_LARGEST_MAX_DENSITY:
                return None
        return (cx, cy, radius)

    CONTAINER_CIRCLE_MARGIN = 1.2          # fragments within 1.2x the container's radius are dropped with it

    def _find_round_containers(self, labels: np.ndarray, stats: np.ndarray,
                                mask_shape: Tuple[int, int], max_area: int) -> dict:
        """Find round containers (glass jar, dish, cup) among the connected components.

        They pick up the plant's green through reflection and transparency, so
        they pass the color tests. Their raw contour is ragged, but their convex
        hull is a near-perfect circle, which a plant rosette's is not.

        Returns:
            {component label: (cx, cy, radius)} for every component judged a container.
        """
        circles = {}
        for i in range(1, stats.shape[0]):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 150:
                continue
            x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                          stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
            obj = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                       offset=(int(x), int(y)))
            if not cnts:
                continue
            circle = self._round_container_circle(cnts, mask_shape, area == max_area)
            if circle is not None:
                circles[i] = circle
        return circles

    def _belongs_to_container(self, label: int, stats: np.ndarray, circles: dict,
                               is_largest: bool) -> bool:
        """Whether a component is a container, or a fragment lying inside one's circle.

        The largest component (the plant) is only dropped if it is itself a container.
        """
        if label in circles:
            return True
        if is_largest:
            return False
        cx = stats[label, cv2.CC_STAT_LEFT] + stats[label, cv2.CC_STAT_WIDTH] / 2
        cy = stats[label, cv2.CC_STAT_TOP] + stats[label, cv2.CC_STAT_HEIGHT] / 2
        return any(math.hypot(cx - ccx, cy - ccy) <= r * self.CONTAINER_CIRCLE_MARGIN
                   for ccx, ccy, r in circles.values())

    def _build_hull_mask(self, mask_shape: Tuple[int, int], plant_points: List[np.ndarray]) -> np.ndarray:
        """Build a dilated convex-hull mask enclosing all kept plant contours.

        Used only as an area limiter (soil between leaves inside the hull is
        still excluded downstream) so nearby leaves count as one plant.

        Args:
            mask_shape: shape of the working mask.
            plant_points: contours kept by `_filter_components`.

        Returns:
            Binary hull mask.
        """
        all_pts = np.vstack(plant_points)
        hull = cv2.convexHull(all_pts)
        hull_mask = np.zeros(mask_shape, dtype=np.uint8)
        cv2.drawContours(hull_mask, [hull], -1, 255, -1)
        return cv2.dilate(hull_mask, np.ones((15, 15), np.uint8))

    def _finalize_mask(self, temp_mask: np.ndarray, hull_mask: np.ndarray) -> np.ndarray:
        """Clip kept components to the hull and clean up edge noise.

        Args:
            temp_mask: filled kept components from `_filter_components`.
            hull_mask: dilated hull mask from `_build_hull_mask`.

        Returns:
            Final binary plant mask.
        """
        final_mask = cv2.bitwise_and(temp_mask, hull_mask)
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel_clean)

    def _find_bright_or_saturated_contours(self, img: np.ndarray, s_thresh: int = 60,
                                            v_thresh: int = 160) -> List[np.ndarray]:
        """Find external contours of regions that are either saturated (colorful) or bright (white/glare).

        Shared first step of `_mask_labels_and_trash` and `mask_artificial_objects`,
        which both start from this same candidate mask before applying their
        own (different) accept/reject heuristics.

        Args:
            img: input image, BGR.
            s_thresh: HSV saturation threshold for "colorful".
            v_thresh: HSV value threshold for "bright".

        Returns:
            List of contours, as returned by `cv2.findContours`.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

        mask_saturated = cv2.threshold(s_ch, s_thresh, 255, cv2.THRESH_BINARY)[1]
        mask_bright = cv2.threshold(v_ch, v_thresh, 255, cv2.THRESH_BINARY)[1]
        combined_mask = cv2.bitwise_or(mask_saturated, mask_bright)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours

    def _mask_labels_and_trash(self, img: np.ndarray) -> np.ndarray:
        """Find anything that looks like a sticker or glass reflection away from the
        image center and paint it black, in place.

        Args:
            img: image to clean, BGR. Modified in place and also returned.

        Returns:
            The same image with labels/glare painted black.
        """
        h_img, w_img = img.shape[:2]
        center_x, center_y = w_img // 2, h_img // 2

        contours = self._find_bright_or_saturated_contours(img)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 600 or area > (h_img * w_img * 0.2):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            dist = np.sqrt(((x + w / 2) - center_x) ** 2 + ((y + h / 2) - center_y) ** 2)

            rect = cv2.minAreaRect(cnt)
            rectangularity = area / (rect[1][0] * rect[1][1]) if (rect[1][0] * rect[1][1]) > 0 else 0
            solidity = area / cv2.contourArea(cv2.convexHull(cnt)) if cv2.contourArea(cv2.convexHull(cnt)) > 0 else 0

            # Objects near the image center are more likely to be the plant itself,
            # so only mask things at least 15% of the image width from center.
            if dist > (w_img * 0.15):
                if rectangularity > 0.70 or solidity > 0.90:
                    cv2.rectangle(img, (x - 20, y - 20), (x + w + 20, y + h + 20), (0, 0, 0), -1)

        return img

    def _apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological close+open to clean up a binary mask.

        Args:
            mask: binary mask.

        Returns:
            Cleaned mask.
        """
        kernel_size = self.morphology['kernel_size']
        iterations = self.morphology['iterations']

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)

        return mask

    def _select_largest_component(self, mask: np.ndarray) -> np.ndarray:
        """Keep only the largest connected component, dropping it entirely if too small.

        Args:
            mask: binary mask.

        Returns:
            Mask with only the largest component (or all-zero if it's
            smaller than `min_area`).
        """
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return mask

        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

        if stats[largest_label, cv2.CC_STAT_AREA] < self.min_area:
            return np.zeros_like(mask)

        new_mask = np.zeros_like(mask)
        new_mask[labels == largest_label] = 255

        return new_mask

    def _fill_holes(self, mask: np.ndarray) -> np.ndarray:
        """Fill enclosed holes in a binary mask via flood-fill from the border.

        Args:
            mask: binary mask.

        Returns:
            Mask with holes filled.
        """
        filled = mask.copy()
        h, w = mask.shape

        filled_canvas = np.zeros((h + 2, w + 2), np.uint8)
        filled_canvas[1:-1, 1:-1] = filled

        cv2.floodFill(filled_canvas, None, (0, 0), 255)
        filled_inverse = filled_canvas[1:-1, 1:-1]
        filled = cv2.bitwise_or(mask, cv2.bitwise_not(filled_inverse))
        return filled

    def get_bounding_box(self, mask: np.ndarray) -> Tuple[int, int, int, int]:
        """Return the bounding box of the mask's non-zero pixels.

        Args:
            mask: binary mask.

        Returns:
            (x, y, w, h), or (0, 0, 0, 0) if the mask is empty.
        """
        coords = cv2.findNonZero(mask)
        if coords is not None:
            return cv2.boundingRect(coords)
        return (0, 0, 0, 0)

    def extract_plant(self, img: np.ndarray, mask: np.ndarray) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int]]:
        """Crop the plant to its bounding box and add an anti-aliased alpha channel from the mask.

        Args:
            img: source image, BGR.
            mask: binary plant mask.

        Returns:
            (plant_bgra, bbox): `plant_bgra` is the cropped BGRA image (or
            None if the mask is empty), `bbox` is its (x, y, w, h).
        """
        coords = cv2.findNonZero(mask)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            plant_roi = img[y:y + h, x:x + w]
            mask_roi = mask[y:y + h, x:x + w]

            # Smooth the mask edges so the PNG alpha channel doesn't look jagged
            mask_roi = cv2.GaussianBlur(mask_roi, (5, 5), 0)

            b, g, r = cv2.split(plant_roi)
            result = cv2.merge([b, g, r, mask_roi])
            return result, (x, y, w, h)
        return None, (0, 0, 0, 0)

    def calculate_mask_area(self, mask: np.ndarray) -> int:
        """Count the number of non-zero (plant) pixels in a mask.

        Args:
            mask: binary mask.

        Returns:
            Pixel area.
        """
        return np.count_nonzero(mask)

    def visualize_mask(self, img: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0),
                        alpha: float = 0.5) -> np.ndarray:
        """Overlay a translucent color on the masked region, for debugging/visualization.

        Args:
            img: input image, BGR.
            mask: binary mask.
            color: overlay color, BGR.
            alpha: overlay opacity (0-1).

        Returns:
            Image with the mask overlay blended in.
        """
        overlay = img.copy()
        overlay[mask > 0] = color
        result = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

        return result

    def mask_artificial_objects(self, img: np.ndarray) -> np.ndarray:
        """Aggressively find and black out stickers/labels/glare of any color.

        More aggressive than `_mask_labels_and_trash`: also uses object
        texture (smooth = likely plastic/paper) and treats objects near the
        image center more cautiously rather than skipping them outright,
        since this is run on a copy used only to help segmentation, not on
        the image that gets saved.

        Args:
            img: input image, BGR. Not modified.

        Returns:
            A cleaned copy of the image with detected objects painted black.
        """
        clean_img = img.copy()
        h_img, w_img = img.shape[:2]

        contours = self._find_bright_or_saturated_contours(img)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # A label must have a sensible size: bigger than noise, smaller than the background
            if area < 600 or area > (h_img * w_img * 0.15):
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            # A. Distance from center: don't want to mask the plant itself, which is
            # usually centered. Labels are typically outside the central 35%.
            dist_center_x = abs((x + w / 2) - w_img / 2)
            dist_center_y = abs((y + h / 2) - h_img / 2)
            is_in_center = dist_center_x < (w_img * 0.18) and dist_center_y < (h_img * 0.18)

            # B. Geometry (rectangularity/solidity)
            rect_area = w * h
            solidity = area / cv2.contourArea(cv2.convexHull(cnt)) if cv2.contourArea(cv2.convexHull(cnt)) > 0 else 0
            rectangularity = area / rect_area if rect_area > 0 else 0

            # C. Texture: plastic/paper labels are smooth (low std-dev)
            roi = img[y:y + h, x:x + w]
            std_dev = np.mean(cv2.meanStdDev(roi)[1])

            should_mask = False

            # Rectangular and smooth -> mask regardless of position
            if rectangularity > 0.75 and solidity > 0.9 and std_dev < 22:
                should_mask = True

            # Off-center and bright/vivid -> mask more aggressively
            if not is_in_center:
                if rectangularity > 0.55 and (solidity > 0.8 or std_dev < 25):
                    should_mask = True

            if should_mask:
                cv2.rectangle(clean_img, (x - 30, y - 30), (x + w + 30, y + h + 30), (0, 0, 0), -1)

        return clean_img
